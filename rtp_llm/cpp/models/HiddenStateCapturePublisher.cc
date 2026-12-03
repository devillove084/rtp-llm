#include "rtp_llm/cpp/models/HiddenStateCapturePublisher.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <time.h>
#include <unistd.h>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>

#include <ATen/ThreadLocalState.h>
#include <ATen/record_function.h>
#include <c10/core/DeviceGuard.h>
#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <c10/util/Exception.h>
#if USING_CUDA
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#elif USING_ROCM
#include <hip/hip_runtime.h>
#include <c10/hip/HIPStream.h>
#endif
#include "rtp_llm/models_py/bindings/core/ExecOps.h"

#include "absl/status/status.h"
#include "autil/TimeUtility.h"

#include "rtp_llm/cpp/utils/Logger.h"
#include "rtp_llm/cpp/utils/ProfilingScope.h"

#include "rtp_llm/models_py/bindings/core/torch_utils/TypeConvert.h"

namespace py = pybind11;

namespace rtp_llm {

namespace {

const char* envOrEmpty(const char* name) {
    const char* value = std::getenv(name);
    return value ? value : "";
}

// Deferred worker marks must share Python time.monotonic_ns()'s clock domain.
int64_t traceTimeNs() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * INT64_C(1000000000) + ts.tv_nsec;
}

#if USING_CUDA
constexpr auto kCaptureRuntimeDomain = DeviceRuntimeDomain::CUDA;
static_assert(cudaErrorIllegalAddress == 700 && cudaErrorAssert == 710 && cudaErrorLaunchFailure == 719
                  && cudaErrorLaunchTimeout == 702 && cudaErrorHardwareStackError == 714
                  && cudaErrorIllegalInstruction == 715 && cudaErrorMisalignedAddress == 716
                  && cudaErrorInvalidAddressSpace == 717 && cudaErrorInvalidPc == 718,
              "ServingDeviceHealth CUDA runtime code mapping changed");
#elif USING_ROCM
constexpr auto kCaptureRuntimeDomain = DeviceRuntimeDomain::HIP;
static_assert(hipErrorIllegalAddress == 700 && hipErrorAssert == 710 && hipErrorLaunchFailure == 719,
              "ServingDeviceHealth HIP runtime code mapping changed");
#endif

#if USING_CUDA || USING_ROCM
bool isCaptureRuntimeDevice(c10::DeviceType type) {
    // ROCm also exposes HIP streams through a CUDA facade in PyTorch.
    return type == c10::DeviceType::CUDA
#if USING_ROCM
           || type == c10::DeviceType::HIP
#endif
        ;
}
#endif

// Keep this union in sync with hidden_state_capture.py::_FATAL_CAPTURE_MARKERS.
// Lowercase during comparison, avoiding allocations on allocator failure paths.
bool isFatalCaptureMessage(std::string_view message, bool batch_allocation = false) noexcept {
    const auto contains = [&](std::string_view marker) {
        return std::search(message.begin(), message.end(), marker.begin(), marker.end(),
                           [](unsigned char ch, char expected) { return std::tolower(ch) == expected; }) != message.end();
    };
    if (!batch_allocation) {
        for (const std::string_view marker : {"out of memory", "outofmemoryerror", "cudaerrormemoryallocation",
                                              "hiperroroutofmemory", "cublas_status_alloc_failed", "cusparse_status_alloc_failed",
                                              "cudnn_status_alloc_failed", "hipblas_status_alloc_failed", "rocblas_status_memory_error"}) {
            if (contains(marker)) {
                return true;
            }
        }
    }
    for (const std::string_view marker : {"cuda error",
                                          "cuda driver error",
                                          "cuda runtime error",
                                          "hip error",
                                          "hip runtime error",
                                          "cublas_status_execution_failed",
                                          "cusparse_status_execution_failed",
                                          "cudnn_status_execution_failed",
                                          "hipblas_status_execution_failed",
                                          "rocblas_status_internal_error",
                                          "illegal memory access",
                                          "illegal address",
                                          "invalid device pointer",
                                          "misaligned address",
                                          "device-side assert",
                                          "device side assert",
                                          "launch failure",
                                          "launch failed",
                                          "launch timed out",
                                          "launch_failure",
                                          "launch_failed",
                                          "cudaerrorlaunchfailure",
                                          "hiperrorlaunchfailure",
                                          "cudaerrorillegaladdress",
                                          "cuda_error_illegal_address",
                                          "hiperrorillegaladdress",
                                          "nccl error",
                                          "collective failed",
                                          "collective failure",
                                          "collective operation timeout",
                                          "collective timed out"}) {
        if (contains(marker)) {
            return true;
        }
    }
    return false;
}

// py::getattr with a default clears every Python error, not just AttributeError.
py::object optionalAttribute(py::handle object, const char* name) {
    try {
        return py::getattr(object, name);
    } catch (const py::error_already_set& error) {
        if (!error.matches(PyExc_AttributeError)) {
            throw;
        }
        return py::none();
    }
}

bool isFatalCapturePythonException(py::handle error, bool& allocation) {
    allocation = py::isinstance(error, py::handle(PyExc_MemoryError));
    if (allocation || (py::isinstance(error, py::handle(PyExc_BaseException))
                       && !py::isinstance(error, py::handle(PyExc_Exception)))) {
        return true;
    }

    const auto torch_module = py::module_::import("torch");
    for (const char* name : {"OutOfMemoryError", "AcceleratorError"}) {
        const auto type = optionalAttribute(torch_module, name);
        if (!type.is_none() && py::isinstance(error, type)) {
            allocation = std::string_view(name) == "OutOfMemoryError";
            return true;
        }
    }
    const auto distributed = optionalAttribute(torch_module, "distributed");
    const auto dist_error  = optionalAttribute(distributed, "DistError");
    return !dist_error.is_none() && py::isinstance(error, dist_error);
}

constexpr char kBlockOutput[] = "block_output";

// The file store takes one entire batch. Build its expected positional receipts before
// any key can be committed, sharing the codec's field layout across equal-length samples.
struct MixedFileBatch {
    explicit MixedFileBatch(const HiddenStateCaptureStorageConfig& storage, int64_t width, const std::string& stage):
        wire(py::module_::import("rtp_llm.utils.hidden_state_file_codec")),
        codec(storage.compression == "none" ? "raw" : "zstd"), width(width) {
        for (const auto& slot : storage.aux_layers) {
            aux_layers.append(py::dict(py::arg("layer_id") = slot.layer_id, py::arg("dtype") = slot.dtype,
                                       py::arg("stage") = stage));
        }
    }

    void addLength(int64_t length) {
        py::int_ t(length);
        lengths.append(t);
        if (!receipts.contains(t)) {
            auto doc = wire.attr("mixed_metadata")(aux_layers, t, width, codec);
            py::dict shapes, dtypes;
            for (auto field : wire.attr("field_specs")(doc)) {
                auto spec = py::cast<py::tuple>(field);
                shapes[spec[0]] = py::tuple(spec[1]);
                dtypes[spec[0]] = spec[2];
            }
            receipts[t] = py::dict(py::arg("shapes") = shapes, py::arg("dtypes") = dtypes);
        }
    }

    py::object wire;
    const char* codec;
    int64_t width;
    py::list aux_layers, lengths;
    py::dict receipts;
};

}  // namespace

class HiddenStateCapturePublisher::CaptureFailure final: public std::runtime_error {
public:
    CaptureFailure(FailureStage failure_stage, FailureDisposition failure_disposition, std::string error_message,
                   bool message_classified = false):
        std::runtime_error(std::move(error_message)),
        failure_stage_(failure_stage),
        failure_disposition_(failure_disposition),
        message_classified_(message_classified) {}

    // perform() knows the operation context but not the owner. Carry the original
    // exception to the owner boundary instead of classifying it on both sides.
    CaptureFailure(FailureStage stage, FailureDisposition disposition, const char* context,
                   const py::error_already_set& error):
        CaptureFailure(stage, disposition, std::string(context)) {
        python_error_ = error;
    }

    CaptureFailure classified(HiddenStateCapturePublisher& owner, bool current_batch = false) const {
        if (!python_error_) {
            return *this;
        }
        auto result = fromPython(owner, failure_stage_, failure_disposition_, *python_error_, current_batch);
        return CaptureFailure(failure_stage_, result.failureDisposition(), std::string(what()) + ": " + result.what(), true);
    }

    static CaptureFailure fromPython(HiddenStateCapturePublisher& owner, FailureStage stage,
                                     FailureDisposition disposition, const py::error_already_set& error, bool allow_allocation = false) {
        return fromPython(owner, stage, disposition, error.value(), &error, allow_allocation);
    }

    static CaptureFailure fromPython(HiddenStateCapturePublisher& owner, FailureStage stage,
                                     FailureDisposition disposition, py::handle value,
                                     const py::error_already_set* raised = nullptr, bool allow_allocation = false) {
        py::gil_scoped_acquire gil;
        const char* fallback = "unable to classify publisher Python error";
        try {
            bool allocation = false;
            const bool typed_fatal = isFatalCapturePythonException(value, allocation);
            // A secondary allocation failure may mask the actual device/transfer error.
            const bool batch_allocation = allow_allocation && allocation
                && !py::reinterpret_steal<py::object>(PyException_GetCause(value.ptr()))
                && !py::reinterpret_steal<py::object>(PyException_GetContext(value.ptr()));
            if (batch_allocation) {
                disposition = FailureDisposition::OPERATIONAL;
            } else if (typed_fatal) {
                disposition = FailureDisposition::FATAL;
                owner.latchFatal(nullptr);
            }
            fallback = raised ? "unable to format publisher Python error" : "unable to format asynchronous publisher error";
            std::string message = py::str(value).cast<std::string>();
            // Eagle drain flattens multiple future exceptions to their messages,
            // discarding types. An empty second drain cannot recover that evidence.
            const bool opaque_drain = raised && (stage == FailureStage::STORE || stage == FailureStage::SHUTDOWN)
                && message.find(" asynchronous Mooncake puts failed after draining all accepted futures:") != std::string::npos;
            if (opaque_drain || ((!typed_fatal || batch_allocation) && isFatalCaptureMessage(message, batch_allocation))) {
                disposition = FailureDisposition::FATAL;
                owner.latchFatal(nullptr);
            }
            // Keep diagnostic frames without error.what(), which would call __str__ again.
            if (raised) {
                message = std::string(Py_TYPE(value.ptr())->tp_name) + ": " + message;
                if (raised->trace() && !raised->trace().is_none()) {
                    auto frames = py::module_::import("traceback").attr("format_tb")(raised->trace());
                    message += "\n" + py::str("").attr("join")(frames).cast<std::string>();
                }
            }
            return CaptureFailure(stage, disposition, std::move(message), true);
        } catch (...) {
            owner.latchFatal(fallback);
            PyErr_Clear();
            return CaptureFailure(stage, FailureDisposition::FATAL, fallback, true);
        }
    }

    FailureStage failureStage() const {
        return failure_stage_;
    }

    FailureDisposition failureDisposition() const {
        return failure_disposition_;
    }
    bool messageClassified() const { return message_classified_; }

private:
    FailureStage       failure_stage_;
    FailureDisposition failure_disposition_;
    bool               message_classified_;
    std::optional<py::error_already_set> python_error_;
};

#if USING_CUDA || USING_ROCM
template<typename Operation>
void HiddenStateCapturePublisher::checkDeviceOperation(int resource_device,
                                                       DeviceRuntimeOperation operation,
                                                       Operation&& invoke) {
    int32_t result = 0;
    const bool performed = runServingDeviceOperation(
        owner_ ? serving_device_health_.get() : nullptr,
        kCaptureRuntimeDomain,
        local_rank_,
        resource_device,
        operation,
        [](int& current) {
#if USING_CUDA
            return cudaGetDevice(&current);
#else
            return hipGetDevice(&current);
#endif
        },
        std::forward<Operation>(invoke),
        result);
    if (!performed || result != 0) {
        // Failed/unknown fences never authorize payload release. Latch before
        // formatting (which can allocate), independently of serving attribution.
        latchFatal(nullptr);
        throw CaptureFailure(FailureStage::STORE,
                             FailureDisposition::FATAL,
                             "capture completion failed: operation=" + std::to_string(static_cast<int>(operation))
                                 + " device=" + std::to_string(resource_device) + " code=" + std::to_string(result)
                                 + (performed ? "" : " (device ownership not verified)"));
    }
}
#endif

struct HiddenStateCapturePublisher::PublishTask {
    at::ThreadLocalState          thread_state;
    torch::Tensor                 packed;
    torch::Tensor                 input_ids;
    torch::Tensor                 input_lengths;
    torch::Tensor                 request_ids;
    std::vector<int64_t>          ids;
    std::shared_ptr<torch::Event> ready;
    std::optional<c10::Stream>    producer_stream;
    std::optional<c10::Stream>    worker_stream;
    std::vector<torch::Tensor>    payloads;
    bool                          store_attempted{false};
    bool                          store_flushed{false};
    bool                          local_complete{false};
    bool                          local_fenced{false};
    bool                          succeeded{false};
    bool                          dropped{false};
    bool                          has_receipts{false};
    std::vector<std::optional<FileCaptureResult>> file_results;
    bool                          cleanup_started{false};
    std::chrono::steady_clock::time_point completion_retry_after{};
    int64_t                       quota_bytes{0};
    int64_t                       submit_ns{0}, submit_tid{0}, dequeue_ns{0}, producer_ready_ns{0};
};

template<typename Operation>
decltype(auto) HiddenStateCapturePublisher::perform(FailureStage       failure_stage,
                                                    FailureDisposition failure_disposition,
                                                    const char*        context,
                                                    Operation&&        operation) {
    try {
        return operation();
    } catch (const CaptureFailure&) {
        throw;
    } catch (const py::error_already_set& error) {
        throw CaptureFailure(failure_stage, failure_disposition, context, error);
    } catch (const c10::Error&) {
        throw;
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& e) {
        throw CaptureFailure(failure_stage,
                             isFatalCaptureMessage(e.what()) ? FailureDisposition::FATAL : failure_disposition,
                             std::string(context) + ": " + e.what());
    } catch (...) {
        throw CaptureFailure(failure_stage, failure_disposition, std::string(context) + " with an unknown exception");
    }
}

std::string HiddenStateCapturePublisher::resolveMixedFileStage(py::handle model) {
    // A subclass may replace forward without replacing the canonical hook (or vice versa).
    // Only a declaration on the concrete model class certifies both for this producer.
    auto stage = py::type::of(model).attr("__dict__").attr("get")("hidden_state_capture_aux_stage");
    return PyUnicode_CheckExact(stage.ptr()) && stage.cast<std::string>() == kBlockOutput ? kBlockOutput : "";
}

HiddenStateCapturePublisher::HiddenStateCapturePublisher(int64_t                      layer_count,
                                                         int64_t                      hidden_size,
                                                         HiddenStateCaptureDtype      capture_dtype,
                                                         c10::ScalarType              model_dtype,
                                                         bool                         owner,
                                                         int                          local_rank,
                                                         kmonitor::MetricsReporterPtr metrics_reporter,
                                                         HiddenStateCaptureLimits     limits,
                                                         std::vector<int64_t>         layer_ids,
                                                         HiddenStateCaptureStorageConfig storage,
                                                         std::string mixed_file_stage):
    layer_count_(layer_count),
    layer_ids_(std::move(layer_ids)),
    hidden_size_(hidden_size),
    local_rank_(local_rank),
    limits_(limits),
    capture_dtype_(capture_dtype),
    model_dtype_(model_dtype),
    owner_(owner),
    storage_(std::move(storage)),
    file_store_dir_(storage_.resolvedStorageDir()),
    mixed_file_(storage_.usesMixedFileFormat()),
    mixed_file_stage_(std::move(mixed_file_stage)),
    fp8_layers_(mixed_file_ ? std::count_if(storage_.aux_layers.begin(), storage_.aux_layers.end(),
                                            [](const auto& s) { return s.dtype == "fp8_e4m3"; }) :
                              (capture_dtype_ == HiddenStateCaptureDtype::FP8_E4M3 ? layer_count_ : 0)),
    fp4_layers_(std::count_if(storage_.aux_layers.begin(), storage_.aux_layers.end(),
                              [](const auto& s) { return s.dtype == "nvfp4"; })),
#if USING_CUDA
    fused_file_fp8_(owner_ && !mixed_file_ && !file_store_dir_.empty() && capture_dtype_ == HiddenStateCaptureDtype::FP8_E4M3
                    && std::string_view(envOrEmpty("RTP_HIDDEN_STATE_CAPTURE_FUSED_FP8")) == "1"),
#endif
    trace_enabled_(*envOrEmpty("RTP_HIDDEN_STATE_CAPTURE_TRACE_DIR") != 0),
    metrics_reporter_(owner ? std::move(metrics_reporter) : nullptr) {
    capture_enabled_metric_ = registerKmonStatusMetric(metrics_reporter_, "rtp_llm_hidden_state_capture_enabled");
    capture_broken_metric_  = registerKmonStatusMetric(metrics_reporter_, "rtp_llm_hidden_state_capture_broken");
    reservation_lifetime_->publisher = this;
    if (mixed_file_ && mixed_file_stage_ != kBlockOutput) {
        completeFailure("mixed file capture requires a verified block_output stage", FailureStage::INITIALIZATION,
                        FailureDisposition::HARD_CONTRACT, "publisher configuration");
        return;
    }
    int64_t bytes                    = 0;
    if (limits_.max_inflight_samples <= 0 || limits_.max_inflight_bytes <= 0 || limits_.max_inflight_tokens <= 0
        || limits_.max_pending_batches <= 0 || limits_.poll_interval_ms <= 0
        || !storage_.validAuxPlan(layer_ids_, hidden_size_, capture_dtype_)
        || (mixed_file_ && model_dtype_ != torch::kBFloat16) || !payloadBytes(1, bytes)
        || layer_ids_.size() != static_cast<size_t>(layer_count_)
        || std::any_of(layer_ids_.begin(), layer_ids_.end(), [](int64_t id) { return id < 0; })
        || std::unordered_set<int64_t>(layer_ids_.begin(), layer_ids_.end()).size() != layer_ids_.size()) {
        completeFailure("capture requires positive limits and a valid model layout",
                        FailureStage::INITIALIZATION,
                        FailureDisposition::HARD_CONTRACT,
                        "publisher configuration");
        return;
    }
    if (file_store_dir_.find('\0') != std::string::npos || storage_.io_workers <= 0 || storage_.io_depth <= 0
        || (storage_.compression != "none" && storage_.compression != "zstd")
        || storage_.compression_level < -131072 || storage_.compression_level > 22) {
        completeFailure("invalid hidden-state capture storage configuration", FailureStage::INITIALIZATION,
                        FailureDisposition::HARD_CONTRACT, "publisher configuration");
        return;
    }
    if (!owner_ || !capture_enabled_.load(std::memory_order_acquire)) {
        return;
    }
    if (!Py_IsInitialized()) {
        completeFailure("Python interpreter is not initialized",
                        FailureStage::INITIALIZATION,
                        FailureDisposition::HARD_CONTRACT,
                        "publisher worker startup");
        return;
    }
    // Preallocate the exceptional lifetime escape hatch before admitting work;
    // shutdown must not need to allocate while handling an allocator failure.
    quarantine_ = std::make_unique<LifetimeQuarantine>();
    try {
        worker_active_ = true;  // Initialization belongs to the worker and is part of drain.
        worker_ = std::thread(&HiddenStateCapturePublisher::workerLoop, this);
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& error) {
        worker_active_   = false;
        worker_finished_ = true;
        completeFailure(
            error.what(), FailureStage::INITIALIZATION, FailureDisposition::OPERATIONAL, "publisher worker startup");
    }
}

HiddenStateCapturePublisher::~HiddenStateCapturePublisher() {
    {
        // Wait for an in-progress cancellation, then make all surviving tokens
        // inert before destroying any publisher state. No owner is promoted.
        std::lock_guard<std::mutex> lock(reservation_lifetime_->mutex);
        reservation_lifetime_->publisher = nullptr;
    }
    flushAndClose();
    // If shutdown was entered without a live interpreter, intentionally leak the
    // Python handles rather than calling into a finalized interpreter.
    (void)key_provider_.release();
    (void)store_.release();
    (void)trace_mark_.release();
    (void)quantize_fn_.release();
    (void)file_pack_fn_.release();
    (void)host_buffer_too_small_type_.release();
}

bool HiddenStateCapturePublisher::payloadBytes(int64_t tokens, int64_t& bytes, int64_t* store_bytes,
                                               int64_t samples, PublishMetrics* metrics) const {
    if (tokens <= 0 || samples <= 0 || samples > tokens || layer_count_ <= 0 || hidden_size_ <= 0
        || !c10::isFloatingType(model_dtype_) || fp4_layers_ + fp8_layers_ > layer_count_
        || (capture_dtype_ != HiddenStateCaptureDtype::BF16 && capture_dtype_ != HiddenStateCaptureDtype::FP8_E4M3)) {
        return false;
    }
    // Bound the row size before multiplying by T. The FP4 global scale belongs to
    // each sample/slot, not each token or each submitted batch.
    using Wide = __int128_t;
    constexpr auto limit = std::numeric_limits<int64_t>::max();
    const Wide h = hidden_size_;
    const Wide row_width = (Wide(layer_count_) + 1) * h;
    if (row_width > limit) {
        return false;
    }
    const Wide aux = (2 * Wide(layer_count_ - fp4_layers_ - fp8_layers_) + fp8_layers_) * h + fp4_layers_ * (h / 2);
    const Wide scales = Wide(fp8_layers_) * sizeof(float) + fp4_layers_ * (h / 16);
    const Wide wire_row = aux + scales + 2 * h + sizeof(int64_t);
    const Wide row = wire_row + row_width * c10::elementSize(model_dtype_) + sizeof(int64_t);
    const Wide globals = Wide(samples) * fp4_layers_ * sizeof(float);
    const Wide metadata = Wide(samples) * (sizeof(int32_t) + 2 * sizeof(int64_t));
    if (row > limit || row * tokens + globals + metadata > limit) {
        return false;
    }
    bytes = row * tokens + globals + metadata;
    if (store_bytes) {
        *store_bytes = wire_row * tokens + globals;
    }
    if (metrics) {
        metrics->input_ids_bytes = tokens * sizeof(int64_t);
        metrics->auxiliary_hidden_bytes = tokens * aux;
        metrics->last_hidden_bytes = h * 2 * tokens;
        metrics->scale_bytes = tokens * scales + globals;
        metrics->payload_bytes = tokens * wire_row + globals;
    }
    return true;
}

bool HiddenStateCapturePublisher::retainedBytes(const PublishTask& task, int64_t& bytes) const {
    constexpr int64_t limit = std::numeric_limits<int64_t>::max();
    if (task.ids.capacity() > static_cast<size_t>(limit / sizeof(int64_t))) {
        return false;
    }
    bytes = task.ids.capacity() * sizeof(int64_t);
    std::array<const void*, 8> seen{};
    size_t                     count   = 0;
    const auto                 account = [&](const torch::Tensor& tensor) {
        if (!tensor.defined()) {
            return true;
        }
        const auto  storage = tensor.storage();
        const void* id      = storage.unsafeGetStorageImpl();
        if (std::find(seen.begin(), seen.begin() + count, id) != seen.begin() + count) {
            return true;
        }
        if (count == seen.size() || storage.nbytes() > static_cast<size_t>(limit - bytes)) {
            return false;
        }
        seen[count++] = id;
        bytes += storage.nbytes();
        return true;
    };
    if (!account(task.packed) || !account(task.input_ids) || !account(task.input_lengths)
        || !account(task.request_ids)) {
        return false;
    }
    for (const auto& tensor : task.payloads) {
        if (!account(tensor)) {
            return false;
        }
    }
    return true;
}

HiddenStateCaptureAdmissionResult HiddenStateCapturePublisher::tryReserve(int64_t request_id, int64_t valid_tokens, bool strict) {
    if (!owner_) {
        return {ErrorCode::EXECUTION_EXCEPTION, "hidden-state capture publisher is not the owner"};
    }
    using Reason = RtpLLMHiddenStateCaptureMetricsCollector::SkipReason;
    RtpLLMHiddenStateCaptureMetricsCollector collector;
    collector.skip_reason = Reason::UNAVAILABLE;
    const auto reserve = [&]() -> HiddenStateCaptureAdmissionResult {
        int64_t bytes = 0;
        // Outlives the lock so allocation failures cannot run its cancellation
        // callback while holding state_mutex_.
        HiddenStateCaptureReservationPtr reservation;
        try {
            std::lock_guard<std::mutex> lock(state_mutex_);
            collector.has_quota     = true;
            collector.quota_samples = static_cast<int64_t>(reservations_.size()) + quarantined_samples_;
            collector.quota_bytes   = reserved_bytes_ + quarantined_bytes_;
            collector.quota_tokens  = reserved_tokens_ + quarantined_tokens_;
            if (stopping_) {
                return {ErrorCode::CANCELLED, "hidden-state capture publisher is stopping"};
            }
            if (!capture_enabled_.load(std::memory_order_acquire) || fatal_failed_.load(std::memory_order_acquire)) {
                return {ErrorCode::EXECUTION_EXCEPTION, "hidden-state capture publisher is disabled or failed"};
            }
            if (!initialization_complete_) {
                return {ErrorCode::HIDDEN_STATE_CAPTURE_BACKPRESSURE, "hidden-state capture publisher is initializing"};
            }
            if (request_id < 0 || !payloadBytes(valid_tokens, bytes)) {
                collector.skip_reason = Reason::CONFIG;
                return {ErrorCode::INVALID_PARAMS, "invalid hidden-state capture request or payload size"};
            }
            if (bytes > limits_.max_inflight_bytes || valid_tokens > limits_.max_inflight_tokens) {
                collector.skip_reason = Reason::CAPACITY;
                return {ErrorCode::INVALID_PARAMS, "hidden-state capture request exceeds total byte or token capacity"};
            }
            if (reservations_.find(request_id) != reservations_.end()) {
                collector.skip_reason = Reason::CONFIG;
                collector.duplicate_request_id_qps = true;
                return {ErrorCode::INVALID_PARAMS, "hidden-state capture request ID already has a live reservation"};
            }
            if (reservations_.size() >= static_cast<size_t>(limits_.max_inflight_samples)
                || bytes > limits_.max_inflight_bytes - reserved_bytes_
                || valid_tokens > limits_.max_inflight_tokens - reserved_tokens_) {
                collector.skip_reason = Reason::CAPACITY;
                return {ErrorCode::HIDDEN_STATE_CAPTURE_BACKPRESSURE, "hidden-state capture quota is temporarily occupied"};
            }
            const auto generation = ++reservation_generation_;
            auto receipt = strict && !file_store_dir_.empty() ? std::make_unique<std::promise<FileCaptureResult>>() : nullptr;
            reservation           = std::make_shared<HiddenStateCaptureReservation>(
                [lifetime = reservation_lifetime_, request_id, generation]() noexcept {
                    try {
                        std::lock_guard<std::mutex> lock(lifetime->mutex);
                        if (lifetime->publisher) {
                            lifetime->publisher->cancelReserved(request_id, generation);
                        }
                    } catch (const std::exception& error) {
                        RTP_LLM_LOG_WARNING("hidden-state capture reservation cancellation failed: %s", error.what());
                    } catch (...) {
                        RTP_LLM_LOG_WARNING("hidden-state capture reservation cancellation failed with unknown exception");
                    }
                }, receipt ? receipt->get_future().share() : std::shared_future<FileCaptureResult>{});
            reservations_.emplace(request_id, Reservation{generation, valid_tokens, bytes, false, nullptr, {}, {}, nullptr, std::move(receipt)});
            reserved_bytes_ += bytes;
            reserved_tokens_ += valid_tokens;
            return std::move(reservation);
        } catch (const std::bad_alloc&) {
            throw;
        } catch (const std::exception& error) {
            collector.skip_reason = Reason::UNAVAILABLE;
            return {ErrorCode::EXECUTION_EXCEPTION, error.what()};
        }
    };
    auto result = reserve();
    if (!result.ok()) {
        collector.admission_rejected_qps = true;
        reportMetrics(collector);  // No state lock, Python or store access here.
    }
    return result;
}

int64_t HiddenStateCapturePublisher::inflightSamples() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return static_cast<int64_t>(reservations_.size());
}

int64_t HiddenStateCapturePublisher::inflightBytes() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return reserved_bytes_;
}

void HiddenStateCapturePublisher::discardReserved(int64_t request_id) {
    cancelReserved(request_id, std::nullopt, FileCaptureResult::REJECTED);
}

void HiddenStateCapturePublisher::cancelReserved(int64_t request_id, std::optional<uint64_t> generation, FileCaptureResult outcome) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    auto                        entry = reservations_.find(request_id);
    if (entry == reservations_.end() || entry->second.submitted
        || (generation && entry->second.generation != *generation)) {
        return;
    }
    auto receipt = std::move(entry->second.receipt);
    releaseReservation(entry);
    state_changed_.notify_all();
    if (receipt) {
        receipt->set_value(outcome);
    }
}

bool HiddenStateCapturePublisher::shouldPublish() {
    recordBatch();
    if (capture_enabled_.load(std::memory_order_acquire)) {
        return true;
    }
    recordBrokenRejection();
    return false;
}

int64_t HiddenStateCapturePublisher::packedWidth() const {
    return (layer_count_ + 1) * hidden_size_;
}

std::string HiddenStateCapturePublisher::makeRequestKey(int64_t request_id) const {
    if (!file_store_dir_.empty()) {
        return key_provider_.attr("make_store_key")(store_key_namespace_, request_id).cast<std::string>();
    }
    return key_provider_.attr("make_store_key")(request_id).cast<std::string>();
}

std::string HiddenStateCapturePublisher::makeBatchId(uint64_t batch_sequence,
                                                     int64_t  first_request_id,
                                                     int64_t  last_request_id) const {
    return std::string("rtp-forward-") + store_key_namespace_ + "-" + std::to_string(batch_sequence) + "-requests-"
           + std::to_string(first_request_id) + "-" + std::to_string(last_request_id);
}

std::string HiddenStateCapturePublisher::validatePackedLayout(const torch::Tensor& tensor,
                                                              int64_t              expected_rows,
                                                              const c10::Device&   expected_device,
                                                              const std::string&   context) const {
    if (!tensor.defined() || tensor.dim() != 2 || tensor.layout() != torch::kStrided) {
        return context + " must be a rank-2 tensor";
    }
    if (tensor.size(0) != expected_rows) {
        return context + " row count " + std::to_string(tensor.size(0)) + " must match expected row count "
               + std::to_string(expected_rows);
    }
    if (tensor.size(1) != packedWidth()) {
        return context + " width " + std::to_string(tensor.size(1)) + " must match expected packed width "
               + std::to_string(packedWidth());
    }
    if (tensor.scalar_type() != model_dtype_) {
        return context + " dtype must match the model dtype";
    }
    if (tensor.device() != expected_device) {
        return context + " must be on the model input device";
    }
    return {};
}

HiddenStateCaptureStats HiddenStateCapturePublisher::stats() const {
    return {failure_count_.load(std::memory_order_relaxed), broken_rejection_count_.load(std::memory_order_relaxed)};
}

HiddenStateCaptureFatalState HiddenStateCapturePublisher::fatalState() const {
    std::lock_guard<std::mutex> lock(error_mutex_);
    auto                        state = fatal_state_;
    state.failed                      = fatal_failed_.load(std::memory_order_acquire);
    return state;
}

std::string HiddenStateCapturePublisher::diagnostic() const {
    std::lock_guard<std::mutex> lock(error_mutex_);
    return diagnostic_;
}

bool HiddenStateCapturePublisher::rejectRequest(std::string error, bool classified_operational) {
    // Do not reclassify a Python/TP diagnostic containing the exception type name.
    const auto disposition = classified_operational ? FailureDisposition::OPERATIONAL : FailureDisposition::REQUEST_ERROR;
    return completeFailure(error, FailureStage::PREPARE, disposition, "capture contract validation",
                           /*message_classified=*/classified_operational);
}

bool HiddenStateCapturePublisher::rejectDuplicateRequest(int64_t request_id) {
    recordDuplicateRequestId(request_id, std::to_string(request_id), "capture admission metadata");
    return rejectRequest("duplicate capture request id " + std::to_string(request_id));
}

void HiddenStateCapturePublisher::latchFatal(const char* error_message) noexcept {
    // Latch health before any metric/log/string allocation, including when the
    // original failure is an allocator failure. Diagnostics are best-effort.
    capture_enabled_.store(false, std::memory_order_release);
    fatal_failed_.store(true, std::memory_order_release);
    if (!file_store_dir_.empty()) {
        // Wake waiters even for payloads retained in fatal quarantine. No fence/ownership changes.
        std::lock_guard<std::mutex> lock(state_mutex_);
        abandonFileReceiptsLocked();
    }
    if (!error_message) {
        return;  // Latch before formatting; the first diagnostic is filled in afterwards.
    }
    try {
        std::lock_guard<std::mutex> lock(error_mutex_);
        if (!fatal_state_.failed) {
            fatal_state_.message = error_message;
            fatal_state_.failed  = true;
        }
    } catch (...) {}
}

void HiddenStateCapturePublisher::reportMetrics(RtpLLMHiddenStateCaptureMetricsCollector& collector) {
    if (owner_ && metrics_reporter_) {
        metrics_reporter_->report<RtpLLMHiddenStateCaptureMetrics, RtpLLMHiddenStateCaptureMetricsCollector>(
            nullptr, &collector);
    }
}

void HiddenStateCapturePublisher::recordBatch() {
    RtpLLMHiddenStateCaptureMetricsCollector collector;
    collector.batch_qps = true;
    reportMetrics(collector);
}

void HiddenStateCapturePublisher::recordFailure(FailureStage failure_stage, FailureDisposition failure_disposition) {
    failure_count_.fetch_add(1, std::memory_order_relaxed);
    RtpLLMHiddenStateCaptureMetricsCollector collector;
    collector.failure_qps                = true;
    collector.initialization_failure_qps = failure_stage == FailureStage::INITIALIZATION;
    collector.layout_failure_qps         = failure_stage == FailureStage::LAYOUT;
    collector.prepare_failure_qps        = failure_stage == FailureStage::PREPARE;
    collector.quantize_failure_qps       = failure_stage == FailureStage::QUANTIZE;
    collector.store_failure_qps          = failure_stage == FailureStage::STORE;
    collector.shutdown_failure_qps       = failure_stage == FailureStage::SHUTDOWN;
    collector.hard_contract_failure_qps  = failure_disposition == FailureDisposition::HARD_CONTRACT;
    collector.request_error_failure_qps  = failure_disposition == FailureDisposition::REQUEST_ERROR;
    collector.operational_failure_qps    = failure_disposition == FailureDisposition::OPERATIONAL;
    reportMetrics(collector);
}

void HiddenStateCapturePublisher::recordBrokenRejection() {
    broken_rejection_count_.fetch_add(1, std::memory_order_relaxed);
    RtpLLMHiddenStateCaptureMetricsCollector collector;
    collector.broken_rejection_qps = true;
    reportMetrics(collector);
}

void HiddenStateCapturePublisher::recordDuplicateRequestId(int64_t            request_id,
                                                           const std::string& key,
                                                           const char*        source) {
    RtpLLMHiddenStateCaptureMetricsCollector collector;
    collector.duplicate_request_id_qps = true;
    reportMetrics(collector);

    if (!owner_) {
        return;
    }
    RTP_LLM_INTERVAL_LOG(
        300,
        WARN,
        "[TorchSpec hidden-state publisher] rejecting duplicate request id %ld with key [%s] from %s; existing "
        "hidden-state objects will not be overwritten",
        request_id,
        key.c_str(),
        source);
}

void HiddenStateCapturePublisher::recordQuota(bool force) {
    const auto now = std::chrono::steady_clock::now();
    RtpLLMHiddenStateCaptureMetricsCollector collector;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        collector.quota_samples = static_cast<int64_t>(reservations_.size()) + quarantined_samples_;
        collector.quota_bytes   = reserved_bytes_ + quarantined_bytes_;
        collector.quota_tokens  = reserved_tokens_ + quarantined_tokens_;
    }
    if (!force && collector.quota_samples == last_quota_samples_ && collector.quota_bytes == last_quota_bytes_
        && collector.quota_tokens == last_quota_tokens_ && now < next_quota_report_) {
        return;
    }
    last_quota_samples_ = collector.quota_samples;
    last_quota_bytes_   = collector.quota_bytes;
    last_quota_tokens_  = collector.quota_tokens;
    next_quota_report_ = now + std::chrono::milliseconds(std::clamp<int64_t>(limits_.poll_interval_ms, 1, 60000));
    collector.has_quota = true;
    reportMetrics(collector);
    recordCaptureStatus();
}

void HiddenStateCapturePublisher::recordCaptureStatus() {
    bool broken = false;
    {
        std::lock_guard<std::mutex> lock(error_mutex_);
        broken = broken_reason_.has_value() || fatal_failed_.load(std::memory_order_acquire);
    }
    RtpLLMHiddenStateCaptureMetricsCollector collector;
    collector.has_capture_status = true;
    collector.capture_enabled    = capture_enabled_.load(std::memory_order_acquire) ? 1 : 0;
    collector.capture_broken     = broken ? 1 : 0;
    updateKmonStatusMetric(capture_enabled_metric_, collector.capture_enabled);
    updateKmonStatusMetric(capture_broken_metric_, collector.capture_broken);
    reportMetrics(collector);
}

void HiddenStateCapturePublisher::recordPublish(bool success, const PublishMetrics& metrics) {
    RtpLLMHiddenStateCaptureMetricsCollector collector;
    collector.publish_success_qps       = success;
    collector.bf16_publish_qps          = success && !mixed_file_ && capture_dtype_ == HiddenStateCaptureDtype::BF16;
    collector.fp8_publish_qps           = success && !mixed_file_ && capture_dtype_ == HiddenStateCaptureDtype::FP8_E4M3;
    collector.has_publish_latency       = true;
    collector.has_quantize_latency      = metrics.has_quantize_latency;
    collector.has_store_put_latency     = metrics.has_store_put_latency;
    collector.has_publish_payload       = success;
    collector.publish_latency_us        = metrics.publish_latency_us;
    collector.quantize_latency_us       = metrics.quantize_latency_us;
    collector.store_put_latency_us      = metrics.store_put_latency_us;
    collector.publish_request_count     = metrics.request_count;
    collector.publish_token_count       = metrics.token_count;
    collector.publish_payload_bytes     = metrics.payload_bytes;
    collector.publish_input_ids_bytes   = metrics.input_ids_bytes;
    collector.publish_aux_hidden_bytes  = metrics.auxiliary_hidden_bytes;
    collector.publish_last_hidden_bytes = metrics.last_hidden_bytes;
    collector.publish_scale_bytes       = metrics.scale_bytes;
    reportMetrics(collector);
}

bool HiddenStateCapturePublisher::observeAsyncErrors(FailureStage failure_stage, const char* phase) try {
    if (fatal_failed_.load(std::memory_order_acquire)) {
        return false;
    }
    if (!file_store_dir_.empty()) {
        return true;  // File PUTs are synchronous and have no async error FIFO.
    }
    RTP_LLM_PROFILE_SCOPE("hidden_state_capture.observe_async_errors");
    bool       success = true;
    py::object result;
    {
        RTP_LLM_PROFILE_SCOPE("hidden_state_capture.take_async_errors");
        try {
            result = store_.attr("take_async_errors")();
        } catch (const py::error_already_set& error) {
            // This owner has a private store; warmup is synchronous. Before even
            // assigning its first batch ID there is no historical future to lose.
            if (failure_stage == FailureStage::STORE && batch_sequence_.load(std::memory_order_relaxed) == 0) {
                throw CaptureFailure::fromPython(*this, failure_stage, FailureDisposition::OPERATIONAL, error, true);
            }
            throw;
        }
    }
    if (!py::isinstance<py::list>(result)) {
        throw std::runtime_error("EagleMooncakeStore.take_async_errors() must return a list");
    }

    const auto errors = result.cast<py::list>();
    for (const auto error : errors) {
        if (!PyExceptionInstance_Check(error.ptr())) {
            throw std::runtime_error("take_async_errors returned a non-exception entry");
        }
        success           = false;
        const auto failure = CaptureFailure::fromPython(*this, failure_stage, FailureDisposition::OPERATIONAL,
                                                        error, nullptr, failure_stage != FailureStage::SHUTDOWN);
        // The FIFO reports a historical error, not a request ID or a completion fence.
        if (failure.failureDisposition() == FailureDisposition::FATAL) {
            completeFailure(failure.what(), failure_stage, FailureDisposition::FATAL, "asynchronous store completion", true);
            return false;
        }
        completeFailure(std::string("asynchronous publish failure from a previously accepted batch: ") + failure.what(),
                        failure_stage, FailureDisposition::OPERATIONAL, phase, true);
    }
    return success;
} catch (const CaptureFailure&) {
    throw;
} catch (const py::error_already_set& error) {
    // take_error() pops before Eagle appends to its result. A throwing take (or
    // failure inspecting its returned list) may lose an unclassified device fault.
    latchFatal(nullptr);
    const auto failure = CaptureFailure::fromPython(*this, failure_stage, FailureDisposition::FATAL, error);
    return completeFailure(failure.what(), failure_stage, FailureDisposition::FATAL, phase, true);
} catch (...) {
    latchFatal("unable to observe consumed asynchronous store errors");
    throw;
}

bool HiddenStateCapturePublisher::rejectFailure(std::string        error_message,
                                                FailureStage       failure_stage,
                                                FailureDisposition failure_disposition) {
    return completeFailure(error_message, failure_stage, failure_disposition, "capture contract validation");
}

bool HiddenStateCapturePublisher::rejectLayout(std::string layout_error) {
    if (!capture_enabled_.load(std::memory_order_acquire)) {
        return false;
    }
    return rejectFailure(std::move(layout_error), FailureStage::LAYOUT, FailureDisposition::HARD_CONTRACT);
}

bool HiddenStateCapturePublisher::completeFailure(const py::error_already_set& error,
                                                  FailureStage failure_stage, const char* phase, bool allow_allocation) {
    const auto failure = CaptureFailure::fromPython(*this, failure_stage, FailureDisposition::OPERATIONAL, error, allow_allocation);
    return completeFailure(failure.what(), failure_stage, failure.failureDisposition(), phase, true);
}

bool HiddenStateCapturePublisher::completeFailure(const std::string& error_message,
                                                  FailureStage       failure_stage,
                                                  FailureDisposition failure_disposition,
                                                  const char*        phase,
                                                  bool               message_classified) {
    if (!owner_) {
        return false;
    }

    // Native runtime helpers can throw std::runtime_error rather than c10::Error.
    if (!message_classified && isFatalCaptureMessage(error_message)) {
        failure_disposition = FailureDisposition::FATAL;
    }
    // Latch before diagnostics/metrics allocate, especially on allocator failure.
    if (failure_disposition == FailureDisposition::FATAL) {
        latchFatal(error_message.empty() ? "TorchSpec hidden-state publisher failed" : error_message.c_str());
    }

    recordFailure(failure_stage, failure_disposition);
    const auto detail = error_message.empty() ? "TorchSpec hidden-state publisher failed" : error_message;
    {
        std::lock_guard<std::mutex> lock(error_mutex_);
        diagnostic_ = detail;
    }

    const bool disable_capture = failure_stage == FailureStage::INITIALIZATION
                                 || failure_disposition == FailureDisposition::HARD_CONTRACT
                                 || failure_disposition == FailureDisposition::FATAL;
    // A worker failure is sticky owner health, not an error on whichever
    // serving batch happens to finish next.
    if (disable_capture && failure_disposition != FailureDisposition::FATAL) {
        std::lock_guard<std::mutex> lock(error_mutex_);
        capture_enabled_.store(false, std::memory_order_release);
        if (!broken_reason_.has_value()) {
            broken_reason_ = detail;
        }
    }
    recordCaptureStatus();
    if (failure_disposition == FailureDisposition::FATAL) {
        RTP_LLM_LOG_ERROR("[TorchSpec hidden-state publisher] %s encountered a sticky owner fatal failure; "
                          "capture is disabled, no later request is blamed: %s",
                          phase,
                          detail.c_str());
    } else if (disable_capture) {
        RTP_LLM_LOG_ERROR("[TorchSpec hidden-state publisher] %s violated a capture-only contract; disabling capture "
                          "without changing the serving response: %s",
                          phase,
                          detail.c_str());
    } else {
        RTP_LLM_LOG_ERROR("[TorchSpec hidden-state publisher] %s failed for the current capture batch; serving is "
                          "unaffected and capture remains enabled: %s",
                          phase,
                          detail.c_str());
    }
    return false;
}

void HiddenStateCapturePublisher::markTrace(const char* name, const py::list& keys, int64_t ts_ns, int64_t origin_tid) const {
    // Called only on the worker under the publication GIL, never inside the queue mutex.
    if (trace_mark_) {
        try {
            trace_mark_(name, keys, py::arg("ts_ns") = ts_ns,
                        py::arg("origin_tid") = origin_tid ? py::cast(origin_tid) : py::none());
        } catch (const py::error_already_set& error) {
            RTP_LLM_INTERVAL_LOG(300, WARN, "capture timeline mark failed: %s", error.what());
        }
    }
}

void HiddenStateCapturePublisher::initializeStore(int local_rank) {
    if (!file_store_dir_.empty()) {
        // The file protocol uses an ASCII alphanumeric namespace and nonnegative int64 IDs.
        // Only an unset capture-specific override inherits the legacy namespace.
        const char* ns = std::getenv("RTP_HIDDEN_STATE_CAPTURE_KEY_NAMESPACE");
        store_key_namespace_ = ns ? ns : envOrEmpty("MOONCAKE_STORE_KEY_NAMESPACE");
        key_provider_ = perform(FailureStage::INITIALIZATION, FailureDisposition::OPERATIONAL,
                                "failed to import the file capture contract",
                                [] { return py::module_::import("rtp_llm.utils.hidden_state_file_contract"); });
        perform(FailureStage::INITIALIZATION, FailureDisposition::HARD_CONTRACT,
                "invalid file capture key namespace", [&] { (void)makeRequestKey(0); });
        store_ = perform(FailureStage::INITIALIZATION, FailureDisposition::OPERATIONAL,
                         "failed to initialize FileCaptureStore", [&] {
            return py::module_::import("rtp_llm.utils.hidden_state_file_store").attr("FileCaptureStore")(
                file_store_dir_, py::arg("io_workers") = storage_.io_workers, py::arg("io_depth") = storage_.io_depth,
                py::arg("compression") = storage_.compression, py::arg("compression_level") = storage_.compression_level);
        });
        perform(FailureStage::INITIALIZATION, FailureDisposition::HARD_CONTRACT, "invalid file store", [&] {
            const char* method = mixed_file_ ? "put_mixed_batch" : "put_batch";
            if (!PyCallable_Check(optionalAttribute(store_, method).ptr())) {
                throw std::runtime_error(std::string("FileCaptureStore.") + method + " must be callable");
            }
        });
        // Keep put_batch_capacity_ at zero: the file store pipelines the whole batch at its own depth.
        return;
    }

    auto mooncake_module = perform(FailureStage::INITIALIZATION, FailureDisposition::OPERATIONAL,
                                   "failed to import torchspec.transfer.mooncake",
                                   [] { return py::module_::import("torchspec.transfer.mooncake"); });
    key_provider_ = perform(FailureStage::INITIALIZATION, FailureDisposition::OPERATIONAL,
                               "MooncakeConfig.from_env failed",
                               [&] { return mooncake_module.attr("MooncakeConfig").attr("from_env")(); });
    store_key_namespace_ =
        perform(FailureStage::INITIALIZATION,
                FailureDisposition::HARD_CONTRACT,
                "invalid Mooncake store-key namespace contract",
                [&]() {
                    const auto make_key = optionalAttribute(key_provider_, "make_store_key");
                    if (!PyCallable_Check(make_key.ptr())) {
                        throw std::runtime_error("MooncakeConfig.make_store_key must be callable");
                    }
                    (void)make_key(0).cast<std::string>();
                    return key_provider_.attr("store_key_namespace").cast<std::string>();
                });

    perform(FailureStage::INITIALIZATION,
            FailureDisposition::HARD_CONTRACT,
            "invalid Mooncake capture layout contract",
            [&]() {
                const auto configured_hidden_dim = key_provider_.attr("hidden_dim").cast<int64_t>();
                if (configured_hidden_dim != hidden_size_) {
                    throw std::runtime_error("Mooncake hidden_dim " + std::to_string(configured_hidden_dim)
                                             + " does not match RTP hidden size " + std::to_string(hidden_size_));
                }
                const auto configured_layer_count = key_provider_.attr("num_aux_layers").cast<int64_t>();
                if (configured_layer_count != layer_count_) {
                    throw std::runtime_error("Mooncake num_aux_layers " + std::to_string(configured_layer_count)
                                             + " does not match RTP capture layer count "
                                             + std::to_string(layer_count_));
                }
            });

    store_ = perform(FailureStage::INITIALIZATION,
                     FailureDisposition::OPERATIONAL,
                     "failed to construct EagleMooncakeStore",
                     [&]() { return mooncake_module.attr("EagleMooncakeStore")(key_provider_); });
    perform(FailureStage::INITIALIZATION,
            FailureDisposition::HARD_CONTRACT,
            "EagleMooncakeStore does not satisfy the RTP batch publisher contract",
            [&]() {
                for (const char* method_name :
                     {"put_batch", "query_keys", "reclaim_abandoned_capture", "take_async_errors", "flush", "close"}) {
                    if (!PyCallable_Check(optionalAttribute(store_, method_name).ptr())) {
                        throw std::runtime_error(std::string("EagleMooncakeStore.") + method_name
                                                 + " must be callable");
                    }
                }
            });
    perform(FailureStage::INITIALIZATION,
            FailureDisposition::OPERATIONAL,
            "failed to set up EagleMooncakeStore",
            [&]() {
                py::object torch_module = py::module_::import("torch");
                py::object device       = torch_module.attr("device")("cuda:" + std::to_string(local_rank));
                store_.attr("setup")(device);
                store_.attr("warmup_rdma")();
            });
    perform(FailureStage::INITIALIZATION,
            FailureDisposition::HARD_CONTRACT,
            "invalid Mooncake batch PUT capacity",
            [&]() {
                // Match Eagle's actual send branch when known. Stores without
                // private backend details conservatively use configured capacity.
                const auto gpu_direct = optionalAttribute(store_, "_gpu_direct_available");
                const bool gpu_send_available = !gpu_direct.is_none() && gpu_direct.cast<bool>()
                                                && !optionalAttribute(store_, "_gpu_send_buffer").is_none();
                if (!gpu_send_available) {
                    const auto pool_size = optionalAttribute(key_provider_, "async_put_pool_size");
                    put_batch_capacity_  = pool_size.is_none() ? 1 : pool_size.cast<int64_t>();
                    if (put_batch_capacity_ <= 0) {
                        throw std::runtime_error("Mooncake host PUT is disabled (async_put_pool_size <= 0) "
                                                 "and no GPU Direct send buffer is available");
                    }
                    auto type = optionalAttribute(mooncake_module, "CaptureHostBufferTooSmall");
                    if (PyExceptionClass_Check(type.ptr()) && type.ptr() != PyExc_ValueError
                        && PyErr_GivenExceptionMatches(type.ptr(), PyExc_ValueError)) {
                        host_buffer_too_small_type_ = std::move(type);
                    }
                }
            });
}

void HiddenStateCapturePublisher::initialize(int local_rank) {
    if (!owner_) {
        return;
    }

    py::gil_scoped_acquire initialization_gil;
    try {
        initializeStore(local_rank);
        if (trace_enabled_) {
            try {
                auto trace = py::module_::import("rtp_llm.utils.hidden_state_capture_trace");
                trace.attr("start")();
                trace_mark_ = trace.attr("mark");
                if (file_store_dir_.empty()) {
                    trace.attr("instrument_mooncake_store")(store_);
                }
            } catch (const py::error_already_set& error) {
                RTP_LLM_LOG_WARNING("capture timeline setup failed: %s", error.what());
            }
        }
        if (!mixed_file_ && capture_dtype_ == HiddenStateCaptureDtype::FP8_E4M3) {
            quantize_fn_ = perform(FailureStage::INITIALIZATION, FailureDisposition::OPERATIONAL,
                                   file_store_dir_.empty() ? "failed to load TorchSpec FP8 quantizer" :
                                                             "failed to load file capture FP8 quantizer",
                                   [&]() -> py::object {
                                       return file_store_dir_.empty() ?
                                           py::module_::import("torchspec.utils.fp8").attr("quantize_aux_hidden_states") :
                                           key_provider_.attr("quantize_aux_hidden_states");
                                   });
        }
        RTP_LLM_LOG_INFO("TorchSpec hidden-state publisher initialized on local rank %d (%s)",
                         local_rank, file_store_dir_.empty() ? "Mooncake" : "3FS");
        recordCaptureStatus();
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            initialization_complete_ = true;
        }
    } catch (const CaptureFailure& caught) {
        const auto failure = caught.classified(*this);
        if (fatal_failed_.load(std::memory_order_acquire)) {
            completeFailure(failure.what(), failure.failureStage(), FailureDisposition::FATAL,
                            "publisher initialization", failure.messageClassified());
            return;
        }
        const std::string error_message =
            std::string(file_store_dir_.empty() ? "failed to initialize TorchSpec hidden-state publisher; install the TorchSpec runtime "
                                                  "providing torchspec.transfer.mooncake (and torchspec.utils.fp8 for FP8 capture) in the "
                                                  "same Python environment: " : "failed to initialize 3FS hidden-state publisher: ")
            + failure.what();
        // setup() or warmup_rdma() may fail after store_ is assigned. Drop
        // partially initialized Python objects here so shutdown cannot retry
        // initialization while attempting to flush them.
        py::gil_scoped_acquire gil;
        if (file_store_dir_.empty() && store_ && !store_.is_none()) {
            try {
                store_.attr("close")();
            } catch (const py::error_already_set& close_error) {
                const auto close_failure = CaptureFailure::fromPython(*this, FailureStage::INITIALIZATION,
                                                                      FailureDisposition::OPERATIONAL, close_error);
                if (close_failure.failureDisposition() == FailureDisposition::FATAL) {
                    completeFailure(close_failure.what(), FailureStage::INITIALIZATION, FailureDisposition::FATAL,
                                    "partially initialized store close", true);
                    return;
                }
                RTP_LLM_LOG_ERROR("failed to close partially initialized TorchSpec hidden-state store: %s",
                                  close_failure.what());
            } catch (const c10::Error&) {
                throw;
            } catch (const std::bad_alloc&) {
                throw;
            } catch (const std::exception& close_error) {
                RTP_LLM_LOG_ERROR("failed to close partially initialized TorchSpec hidden-state store: %s",
                                  close_error.what());
            }
        }
        trace_mark_      = py::object();
        key_provider_ = py::object();
        store_           = py::object();
        quantize_fn_     = py::object();
        host_buffer_too_small_type_ = py::object();
        completeFailure(error_message,
                        failure.failureStage(),
                        failure.failureDisposition(),
                        "publisher initialization",
            failure.messageClassified());
    }
}

void HiddenStateCapturePublisher::publishOnWorker(PublishTask& task) {
    RTP_LLM_PROFILE_SCOPE("hidden_state_capture.publish");
    const int64_t publish_start_us = autil::TimeUtility::currentTimeInMicroSeconds();
    // Admission may have raced an earlier task disabling this owner. Dropped
    // tasks still fence their producer event before releasing source tensors.
    if (!capture_enabled_.load(std::memory_order_acquire)) {
        return;
    }

    PublishMetrics metrics;
    int64_t        quantize_start_us           = 0;
    int64_t        store_put_start_us          = 0;
    bool           quantize_latency_completed  = false;
    bool           store_put_latency_completed = false;
    int64_t        flushed_request_count       = 0;
    int64_t        flushed_token_count         = 0;

    const auto record_failed_publish = [&]() {
        metrics.publish_latency_us = autil::TimeUtility::currentTimeInMicroSeconds() - publish_start_us;
        recordPublish(/*success=*/false, metrics);
    };
    const auto finish_failure =
        [&](const std::string& error_message, FailureStage failure_stage, FailureDisposition failure_disposition,
            bool message_classified = false) {
            if (metrics.has_quantize_latency && !quantize_latency_completed) {
                metrics.quantize_latency_us = autil::TimeUtility::currentTimeInMicroSeconds() - quantize_start_us;
            }
            if (metrics.has_store_put_latency && !store_put_latency_completed) {
                metrics.store_put_latency_us += autil::TimeUtility::currentTimeInMicroSeconds() - store_put_start_us;
            }
            const auto completion_detail =
                task.store_attempted && !file_store_dir_.empty() ? " (file publication is per key; a failed batch may have committed other keys)" :
                task.store_attempted ? " (prefix with no flush error observed: " + std::to_string(flushed_request_count) + "/"
                                           + std::to_string(metrics.request_count) + " requests, "
                                           + std::to_string(flushed_token_count) + "/" + std::to_string(metrics.token_count)
                                           + " tokens; attempted publication may be partial; unsubmitted suffix, if any,"
                                             " is dropped; completion retries only drain, never re-PUT)" :
                                       std::string();
            completeFailure(error_message + completion_detail, failure_stage, failure_disposition, "runtime publish",
                            message_classified);
            record_failed_publish();
        };

    {
        std::optional<ProfilingScope> gil_scope(std::in_place, "hidden_state_capture.gil_acquire");
        // The guard encloses the catch handlers too. Python exceptions and all
        // local Python handles are destroyed before it releases the GIL.
        py::gil_scoped_acquire gil;
        gil_scope.reset();
        // Poll and flush can surface errors from previously accepted PUTs.
        std::optional<FailureStage> batch_stage = FailureStage::LAYOUT;
        const auto fail_allocation = [&](const std::exception& e) {
            if (!batch_stage) {
                throw;  // Keep the original fatal handling for store-wide operations.
            }
            const auto disposition = isFatalCaptureMessage(e.what(), /*batch_allocation=*/true) ?
                                         FailureDisposition::FATAL : FailureDisposition::OPERATIONAL;
            finish_failure(e.what(), *batch_stage, disposition, true);
        };
        try {
            torch::Tensor last_hidden_states;
            torch::Tensor auxiliary_hidden_view;
            perform(FailureStage::LAYOUT, FailureDisposition::HARD_CONTRACT, "failed to create captured hidden-state views", [&] {
                last_hidden_states    = task.packed.narrow(1, layer_count_ * hidden_size_, hidden_size_);
                auxiliary_hidden_view = task.packed.narrow(1, 0, layer_count_ * hidden_size_);
            });

            batch_stage.reset();
            perform(FailureStage::STORE,
                    FailureDisposition::OPERATIONAL,
                    "TorchSpec hidden-state store async-error polling failed",
                    [&]() { observeAsyncErrors(FailureStage::STORE, "publish start"); });
            if (!capture_enabled_.load(std::memory_order_acquire)) {
                return;
            }

            if (put_completion_pending_) {
                // Only the original task's drain and fence may unblock staging reuse.
                RtpLLMHiddenStateCaptureMetricsCollector collector;
                collector.pending_put_dropped_samples = task.ids.size();
                reportMetrics(collector);
                RTP_LLM_INTERVAL_LOG(300, WARN,
                                     "[TorchSpec hidden-state publisher] skipping admitted batch (first request %ld, "
                                     "%zu samples) without PUT: previous PUT completion is unconfirmed",
                                     task.ids.front(), task.ids.size());
                record_failed_publish();
                return;
            }

            batch_stage = FailureStage::PREPARE;
            // End preparation before admission without shortening any payload lifetime.
            std::optional<ProfilingScope> prepare_scope(std::in_place, "hidden_state_capture.prepare_payload");
            // trySubmit verified shapes and snapshotted the IDs. Pinned length values
            // are only readable here, after processTask fenced the producer.
            task.input_lengths = perform(FailureStage::PREPARE,
                                         FailureDisposition::OPERATIONAL,
                                         "failed to prepare capture request metadata on CPU",
                                         [&] {
                                             py::gil_scoped_release release;
                                             return task.input_lengths.contiguous();
                                         });
            metrics.request_count = task.input_lengths.numel();
            perform(FailureStage::PREPARE,
                    FailureDisposition::REQUEST_ERROR,
                    "capture lengths differ from reservation",
                    [&] {
                        std::lock_guard<std::mutex> lock(state_mutex_);
                        for (int64_t i = 0; i < metrics.request_count; ++i) {
                            const auto entry = reservations_.find(task.ids[i]);
                            if (entry == reservations_.end()
                                || entry->second.tokens != task.input_lengths.data_ptr<int32_t>()[i]) {
                                throw std::runtime_error("capture request length must match its reserved token count");
                            }
                        }
                    });

            metrics.token_count = task.input_ids.numel();

            torch::Tensor stored_auxiliary;
            torch::Tensor stored_last_hidden;
            torch::Tensor hidden_states_scale;
            const auto quantize = [&](bool packed_file, auto&& invoke) {
                RTP_LLM_PROFILE_SCOPE(packed_file ? "hidden_state_capture.file_fp8_pack" : "hidden_state_capture.quantize");
                metrics.has_quantize_latency = true;
                quantize_start_us            = autil::TimeUtility::currentTimeInMicroSeconds();
                py::object quantized_result = perform(
                    FailureStage::QUANTIZE, FailureDisposition::OPERATIONAL,
                    packed_file ? "file FP8 pack failed" : "TorchSpec FP8 quantizer execution failed", invoke);
                if (packed_file && quantized_result.is_none()) {
                    // The fallback times only its quantizer, never a declined probe or payload copies.
                    metrics.has_quantize_latency = false;
                    return;
                }
                auto quantized_tensors = perform(
                    FailureStage::QUANTIZE,
                    FailureDisposition::HARD_CONTRACT,
                    "TorchSpec FP8 quantizer returned an invalid result",
                    [&]() {
                        if (!py::isinstance<py::tuple>(quantized_result)) {
                            throw std::runtime_error("TorchSpec FP8 quantizer must return tensor and scale");
                        }
                        py::tuple quantized = quantized_result.cast<py::tuple>();
                        if (packed_file) {
                            if (quantized.size() != 3) {
                                throw std::runtime_error("file FP8 pack must return codes, scales and final hidden states");
                            }
                            stored_last_hidden = quantized[2].cast<torch::Tensor>();
                            if (!stored_last_hidden.defined() || stored_last_hidden.sizes() != last_hidden_states.sizes()
                                || stored_last_hidden.scalar_type() != torch::kBFloat16
                                || stored_last_hidden.device() != task.packed.device() || !stored_last_hidden.is_contiguous()) {
                                throw std::runtime_error("file FP8 final hidden states must preserve the BF16 final layout");
                            }
                        } else if (quantized.size() != 2) {
                            throw std::runtime_error("TorchSpec FP8 quantizer must return tensor and scale");
                        }
                        auto quantized_hidden = quantized[0].cast<torch::Tensor>();
                        auto quantized_scale  = quantized[1].cast<torch::Tensor>();
                        if (!quantized_hidden.defined() || quantized_hidden.dim() != 2
                            || quantized_hidden.size(0) != auxiliary_hidden_view.size(0)
                            || quantized_hidden.size(1) != auxiliary_hidden_view.size(1)
                            || quantized_hidden.scalar_type() != TORCH_FP8_E4M3_TYPE
                            || quantized_hidden.device() != task.packed.device()) {
                            throw std::runtime_error("TorchSpec FP8 quantized hidden states must preserve the "
                                                           "auxiliary tensor layout");
                        }
                        if (!quantized_scale.defined() || quantized_scale.dim() != 2
                            || quantized_scale.size(0) != auxiliary_hidden_view.size(0)
                            || quantized_scale.size(1) != layer_count_
                            || quantized_scale.scalar_type() != torch::kFloat32
                            || quantized_scale.device() != task.packed.device()) {
                            throw std::runtime_error("TorchSpec FP8 scale must have shape [T, "
                                                     + std::to_string(layer_count_) + "] on the capture device");
                        }
                        return std::make_pair(std::move(quantized_hidden), std::move(quantized_scale));
                    });
                stored_auxiliary            = std::move(quantized_tensors.first);
                hidden_states_scale         = std::move(quantized_tensors.second);
                metrics.quantize_latency_us = autil::TimeUtility::currentTimeInMicroSeconds() - quantize_start_us;
                quantize_latency_completed  = true;
            };
#if USING_CUDA
            // The producer fence and per-request length checks precede this batch-wide pack.
            if (fused_file_fp8_ && task.packed.is_cuda() && !task.packed.is_neg() && !task.packed.is_nested()
                && (model_dtype_ == torch::kBFloat16 || model_dtype_ == torch::kFloat16 || model_dtype_ == torch::kFloat32)) {
                batch_stage = FailureStage::QUANTIZE;
                quantize(true, [&] {
                    if (!file_pack_fn_) {
                        file_pack_fn_ = py::module_::import("rtp_llm.utils.hidden_state_file_fp8_kernel")
                                            .attr("try_pack_file_fp8");
                    }
                    return file_pack_fn_(task.packed, layer_count_);
                });
                batch_stage = FailureStage::PREPARE;
            }
#endif
            if (!mixed_file_ && !stored_last_hidden.defined()) {
                stored_last_hidden = perform(FailureStage::PREPARE, FailureDisposition::OPERATIONAL,
                                             "failed to prepare last hidden states for storage", [&] {
                    py::gil_scoped_release release;
                    return last_hidden_states.to(torch::kBFloat16).contiguous();
                });
                if (capture_dtype_ == HiddenStateCaptureDtype::FP8_E4M3) {
                    batch_stage = FailureStage::QUANTIZE;
                    auto quantizer_input = perform(FailureStage::QUANTIZE, FailureDisposition::OPERATIONAL,
                                                   "failed to prepare TorchSpec FP8 quantizer input", [&] {
                        py::gil_scoped_release release;
                        return auxiliary_hidden_view.contiguous();
                    });
                    quantize(false, [&] { return quantize_fn_(quantizer_input, layer_count_); });
                    batch_stage = FailureStage::PREPARE;
                } else {
                    stored_auxiliary = perform(FailureStage::PREPARE, FailureDisposition::OPERATIONAL,
                                               "failed to prepare BF16 auxiliary hidden states for storage", [&] {
                        py::gil_scoped_release release;
                        return auxiliary_hidden_view.to(torch::kBFloat16).contiguous();
                    });
                }
            }

            torch::Tensor stored_input_ids;
            perform(FailureStage::PREPARE,
                    FailureDisposition::OPERATIONAL,
                    "failed to materialize contiguous hidden-state store payloads",
                    [&]() {
                        // Keep the blocking host-ID conversion/H2D transfer off
                        // the serving Python thread's GIL. Exceptions reacquire
                        // the GIL before perform() inspects them.
                        py::gil_scoped_release release;
                        if (!mixed_file_) {
                            stored_auxiliary = stored_auxiliary.contiguous();
                        }
                        // File writers consume CPU ids directly; device ids stay on their original device
                        // for the store to stage on the worker stream. Mooncake still expects device ids.
                        const auto ids_device = file_store_dir_.empty() ? last_hidden_states.device() : task.input_ids.device();
                        stored_input_ids = task.input_ids.to(torch::TensorOptions().device(ids_device).dtype(torch::kInt64)).contiguous();
                        if (hidden_states_scale.defined()) {
                            hidden_states_scale = hidden_states_scale.contiguous();
                        }
                        if (mixed_file_) {
                            int64_t bytes = 0;
                            if (!payloadBytes(metrics.token_count, bytes, nullptr, metrics.request_count, &metrics)) {
                                throw std::runtime_error("mixed file payload exceeds byte quota");
                            }
                            return;
                        }
                        metrics.input_ids_bytes        = static_cast<int64_t>(stored_input_ids.nbytes());
                        metrics.auxiliary_hidden_bytes = static_cast<int64_t>(stored_auxiliary.nbytes());
                        metrics.last_hidden_bytes      = static_cast<int64_t>(stored_last_hidden.nbytes());
                        metrics.scale_bytes =
                            hidden_states_scale.defined() ? static_cast<int64_t>(hidden_states_scale.nbytes()) : 0;
                        metrics.payload_bytes = metrics.input_ids_bytes + metrics.auxiliary_hidden_bytes
                                                + metrics.last_hidden_bytes + metrics.scale_bytes;
                    });

            // Strong ownership outlives Python lists, partial PUTs and failed
            // flushes. Reservation quota is retained until local completion.
            task.payloads           = {stored_auxiliary, stored_input_ids, stored_last_hidden, hidden_states_scale};
            int64_t retained_bytes  = 0;
            bool    quota_available = retainedBytes(task, retained_bytes);
            if (quota_available && retained_bytes > task.quota_bytes) {
                py::gil_scoped_release      release;
                std::lock_guard<std::mutex> lock(state_mutex_);
                const auto                  extra = retained_bytes - task.quota_bytes;
                quota_available                   = extra <= limits_.max_inflight_bytes - reserved_bytes_;
                if (quota_available) {
                    reservations_.at(task.ids.front()).bytes += extra;
                    reserved_bytes_ += extra;
                    task.quota_bytes += extra;
                }
            }
            if (!quota_available) {
                throw CaptureFailure(FailureStage::PREPARE,
                                     FailureDisposition::OPERATIONAL,
                                     "retained capture tensors exceed reserved byte quota");
            }
            // Preflight the entire batch before the first chunk. Merely finding a
            // foreign key does not transfer its ownership to this reservation.
            batch_stage = FailureStage::STORE;
            py::list                 base_keys;
            std::vector<std::string> source_keys;
            for (const auto id : task.ids) {
                auto key = makeRequestKey(id);
                base_keys.append(key);
                if (file_store_dir_.empty()) {
                    // EagleMooncakeStore.TENSOR_SUFFIXES, including payloads not produced by this layout.
                    std::vector<std::string> keys{key + "_hs", key + "_hss", key + "_tgt", key + "_ids", key + "_lhs", key + "_ready"};
                    source_keys.insert(source_keys.end(), keys.begin(), keys.end());
                    std::lock_guard<std::mutex> lock(state_mutex_);
                    auto& reservation = reservations_.at(id);
                    reservation.base_key = std::move(key);
                    reservation.keys = std::move(keys);
                }
            }
            if (trace_mark_) {
                markTrace("publisher.submit", base_keys, task.submit_ns, task.submit_tid);
                markTrace("publisher.dequeue", base_keys, task.dequeue_ns);
                markTrace("publisher.producer_ready", base_keys, task.producer_ready_ns);
            }
            // FileCaptureStore atomically refuses replacement; no remote ownership ledger is needed.
            if (file_store_dir_.empty()) {
                if (fatal_failed_.load(std::memory_order_acquire)) {
                    return;
                }
                const auto existing = perform(FailureStage::STORE,
                                              FailureDisposition::OPERATIONAL,
                                              "source-key preflight query failed",
                                              [&]() { return querySourceKeys(source_keys); });
                for (const auto& key : source_keys) {
                    if (existing[py::str(key)].cast<bool>()) {
                        throw CaptureFailure(FailureStage::STORE,
                                             FailureDisposition::REQUEST_ERROR,
                                             "capture source key already exists; refusing to overwrite it: " + key);
                    }
                }
            }
            py::dict capture_metadata;
            std::optional<MixedFileBatch> mixed;
            if (mixed_file_) {
                mixed.emplace(storage_, hidden_size_, mixed_file_stage_);
            } else {
                capture_metadata["capture_layer_ids"] = layer_ids_;
            }

            const auto request_count    = metrics.request_count;
            const auto batch_sequence   = batch_sequence_.fetch_add(1, std::memory_order_relaxed) + 1;
            const auto batch_id         = makeBatchId(batch_sequence, task.ids.front(), task.ids.back());
            const auto chunk_capacity   = put_batch_capacity_ > 0 ? std::min(put_batch_capacity_, request_count) :
                                                                   request_count;
            int64_t    token_offset     = 0;
            for (int64_t chunk_begin = 0; chunk_begin < request_count;) {
                if (!capture_enabled_.load(std::memory_order_acquire)) {
                    return;
                }
                const auto chunk_count        = std::min(chunk_capacity, request_count - chunk_begin);
                const auto chunk_first_id     = task.ids[chunk_begin];
                const auto chunk_last_id      = task.ids[chunk_begin + chunk_count - 1];
                const auto chunk_id           = chunk_count == request_count ? batch_id :
                                                     batch_id + "-chunk-" + std::to_string(chunk_begin / chunk_capacity + 1)
                                                         + "-requests-" + std::to_string(chunk_first_id) + "-"
                                                         + std::to_string(chunk_last_id);
                const auto chunk_token_offset = token_offset;
                py::list batch_keys;
                py::list batch_hidden_states;
                py::list batch_input_ids;
                py::list batch_last_hidden_states;
                py::list batch_hidden_states_scale;
                for (int64_t i = chunk_begin; i < chunk_begin + chunk_count; ++i) {
                    const int64_t length     = task.input_lengths.data_ptr<int32_t>()[i];
                    batch_keys.append(base_keys[i]);
                    if (mixed) {
                        mixed->addLength(length);
                    } else {
                        batch_hidden_states.append(stored_auxiliary.narrow(0, token_offset, length));
                        batch_last_hidden_states.append(stored_last_hidden.narrow(0, token_offset, length));
                    }
                    batch_input_ids.append(stored_input_ids.narrow(0, token_offset, length));
                    if (hidden_states_scale.defined()) {
                        batch_hidden_states_scale.append(hidden_states_scale.narrow(0, token_offset, length));
                    }
                    token_offset += length;
                }

                prepare_scope.reset();
                {
                    // Preserve the source batch ID and identify the actual store chunk.
                    ProfilingScope batch_marker(chunk_id.c_str());
                }
                std::optional<ProfilingScope> admit_scope(std::in_place, "hidden_state_capture.put_batch_admit");
                metrics.has_store_put_latency = true;
                store_put_start_us            = autil::TimeUtility::currentTimeInMicroSeconds();
                store_put_latency_completed   = false;
                py::object acceptance;
                // A throwing/partial PUT may already expose ready keys. Record
                // exactly this chunk before entering the store, not its suffix.
                const bool previous_store_attempted = task.store_attempted;
                const bool previous_store_flushed   = task.store_flushed;
                if (file_store_dir_.empty()) {
                    const auto attempt = std::make_shared<PutAttempt>();
                    std::lock_guard<std::mutex> lock(state_mutex_);
                    for (int64_t i = chunk_begin; i < chunk_begin + chunk_count; ++i) {
                        reservations_.at(task.ids[i]).put_attempted = attempt;
                    }
                }
                task.store_attempted = true;
                // A previous chunk's drain cannot cover a new, possibly partial PUT.
                task.store_flushed = false;
                // Host submit can enqueue before registering its future. An empty flush
                // is not a receipt; require valid metadata or a certified pre-staging rejection.
                if (put_batch_capacity_ != 0) {
                    batch_stage.reset();
                }
                // Once inside the store, a missing or malformed receipt proves nothing.
                if (task.has_receipts) { task.file_results.resize(request_count); }
                const auto read_file_result = [&](int64_t i, py::handle value, bool only_confirmed) {
                    if (!py::isinstance<py::dict>(value)) { return false; }
                    auto item = py::reinterpret_borrow<py::dict>(value);
                    if (!item.contains("key") || !PyUnicode_CheckExact(item["key"].ptr())
                        || !py::object(item["key"]).equal(py::object(batch_keys[i]))
                        || !item.contains("status") || !PyUnicode_CheckExact(item["status"].ptr())) { return false; }
                    const auto status = py::cast<std::string>(item["status"]);
                    FileCaptureResult result;
                    if (status == "confirmed" || status == "unknown") {
                        if (!item.contains("file_sha256") || !PyUnicode_CheckExact(item["file_sha256"].ptr())) { return false; }
                        result.file_sha256 = py::cast<std::string>(item["file_sha256"]);
                        if (result.file_sha256.size() != 64 || result.file_sha256.find_first_not_of("0123456789abcdef") != std::string::npos) {
                            return false;
                        }
                        result.code = status == "confirmed" ? FileCaptureResult::PUBLISHED : FileCaptureResult::UNKNOWN;
                    } else if (status == "not_attempted" || status == "failed") {
                        result.code = status == "failed" ? FileCaptureResult::FAILED : FileCaptureResult::NOT_ATTEMPTED;
                    } else { return false; }
                    if (only_confirmed && result.code != FileCaptureResult::PUBLISHED) { return false; }
                    task.file_results[chunk_begin + i] = std::move(result);
                    return true;
                };
                try {
                    RTP_LLM_PROFILE_SCOPE("hidden_state_capture.put_batch_python");
                    if (mixed) {
                        // File dispatch always receives one whole fenced batch, including its original strides.
                        acceptance = store_.attr("put_mixed_batch")(chunk_id, batch_keys, task.packed, batch_input_ids,
                                                                    mixed->lengths, py::arg("aux_layers") = mixed->aux_layers);
                    } else if (hidden_states_scale.defined()) {
                        acceptance = store_.attr("put_batch")(py::arg("batch_id")            = chunk_id,
                                                              py::arg("request_ids")         = batch_keys,
                                                              py::arg("hidden_states")       = batch_hidden_states,
                                                              py::arg("input_ids")           = batch_input_ids,
                                                              py::arg("last_hidden_states")  = batch_last_hidden_states,
                                                              py::arg("hidden_states_scale") = batch_hidden_states_scale,
                                                              py::arg("capture_metadata")    = capture_metadata);
                    } else {
                        acceptance = store_.attr("put_batch")(py::arg("batch_id")           = chunk_id,
                                                              py::arg("request_ids")        = batch_keys,
                                                              py::arg("hidden_states")      = batch_hidden_states,
                                                              py::arg("input_ids")          = batch_input_ids,
                                                              py::arg("last_hidden_states") = batch_last_hidden_states,
                                                              py::arg("capture_metadata")   = capture_metadata);
                    }
                } catch (const py::error_already_set& e) {
                    if (!batch_stage && e.type().ptr() == host_buffer_too_small_type_.ptr()) {
                        // The host capacity check covers the whole chunk before any staging or submit.
                        // Restore only this attempt before diagnostics; the prefix still owns its keys.
                        {
                            std::lock_guard<std::mutex> lock(state_mutex_);
                            for (int64_t i = chunk_begin; i < chunk_begin + chunk_count; ++i) {
                                reservations_.at(task.ids[i]).put_attempted.reset();
                            }
                        }
                        task.store_attempted = previous_store_attempted;
                        task.store_flushed   = previous_store_flushed;
                        batch_stage          = FailureStage::STORE;
                        throw CaptureFailure(FailureStage::STORE, FailureDisposition::REQUEST_ERROR,
                                             "capture host buffer too small for batch [" + chunk_id + "]: "
                                                 + py::str(e.value()).cast<std::string>(), true);
                    }
                    if (!batch_stage) {
                        latchFatal(nullptr);
                    }
                    // FileCaptureStore joins its prepare tasks and reports ordered commit receipts.
                    // Classify the original exception, not the wrapper (typed device errors can
                    // have an innocuous message). Never attribute the failed key to the prefix.
                    auto detail = e.value();
                    if (task.has_receipts) {
                        auto results = optionalAttribute(detail, "file_receipts");
                        if (py::isinstance<py::tuple>(results) && py::len(results) == chunk_count) {
                            for (int64_t i = 0; i < chunk_count; ++i) {
                                read_file_result(i, results[py::int_(i)], false);
                            }
                        }
                    }
                    std::string batch_detail;
                    std::string failed_key;
                    if (!file_store_dir_.empty() && chunk_count > 1
                        && py::isinstance(detail, py::module_::import("rtp_llm.utils.hidden_state_file_store").attr("CaptureBatchError"))) {
                        failed_key = detail.attr("failed_key").cast<std::string>();
                        batch_detail = "committed_keys=" + py::repr(detail.attr("committed_keys")).cast<std::string>()
                                       + "; first unconfirmed key=" + failed_key + "; ";
                        auto cause = py::reinterpret_steal<py::object>(PyException_GetCause(detail.ptr()));
                        if (cause) {
                            detail = std::move(cause);
                        }
                    }
                    if (!file_store_dir_.empty()) {
                        // Joined preparation futures are independent exceptions on Python 3.10.
                        // Inspect them (and both chaining edges) before classifying the primary I/O error.
                        std::vector<py::object> pending{e.value()};
                        std::unordered_set<PyObject*> seen;
                        while (!pending.empty()) {
                            auto error = std::move(pending.back());
                            pending.pop_back();
                            if (!seen.insert(error.ptr()).second) {
                                continue;
                            }
                            if (!PyExceptionInstance_Check(error.ptr())) {
                                throw CaptureFailure(FailureStage::STORE, FailureDisposition::FATAL,
                                                     "invalid file store additional_errors entry", true);
                            }
                            if (error.ptr() != e.value().ptr() && error.ptr() != detail.ptr()) {
                                const auto nested = CaptureFailure::fromPython(*this, FailureStage::STORE,
                                    FailureDisposition::OPERATIONAL, error, nullptr, true);
                                if (nested.failureDisposition() == FailureDisposition::FATAL) {
                                    throw CaptureFailure(FailureStage::STORE, FailureDisposition::FATAL,
                                                         batch_detail + nested.what(), true);
                                }
                            }
                            for (auto next : {PyException_GetCause, PyException_GetContext}) {
                                if (auto child = py::reinterpret_steal<py::object>(next(error.ptr()))) {
                                    pending.push_back(std::move(child));
                                }
                            }
                            auto additional = optionalAttribute(error, "additional_errors");
                            if (!additional.is_none()) {
                                if (!py::isinstance<py::tuple>(additional)) {
                                    throw CaptureFailure(FailureStage::STORE, FailureDisposition::FATAL,
                                                         "invalid file store additional_errors tuple", true);
                                }
                                for (auto child : additional) {
                                    pending.push_back(py::reinterpret_borrow<py::object>(child));
                                }
                            }
                        }
                    }
                    const auto failure = CaptureFailure::fromPython(*this, FailureStage::STORE,
                        batch_stage ? FailureDisposition::OPERATIONAL : FailureDisposition::FATAL, detail, &e,
                        batch_stage.has_value());
                    const auto python_error = batch_detail + failure.what();
                    if (failure.failureDisposition() == FailureDisposition::FATAL) {
                        throw CaptureFailure(FailureStage::STORE, FailureDisposition::FATAL, python_error, true);
                    }
                    if (py::isinstance(detail, py::handle(PyExc_FileExistsError))) {
                        if (file_store_dir_.empty()) {
                            recordDuplicateRequestId(chunk_first_id, batch_keys[0].cast<std::string>(), "Mooncake batch admission");
                        } else {
                            for (int64_t i = 0; i < chunk_count; ++i) {
                                const auto key = batch_keys[i].cast<std::string>();
                                if (chunk_count == 1 || key == failed_key) {
                                    recordDuplicateRequestId(task.ids[chunk_begin + i], key, "capture batch admission");
                                    break;
                                }
                            }
                        }
                        throw CaptureFailure(FailureStage::STORE,
                                             FailureDisposition::REQUEST_ERROR,
                                             "TorchSpec hidden-state store rejected duplicate request keys for batch ["
                                                 + chunk_id + "]: " + python_error, true);
                    }
                    throw CaptureFailure(FailureStage::STORE,
                                         FailureDisposition::OPERATIONAL,
                                         "failed to admit TorchSpec hidden-state batch [" + chunk_id
                                             + "]: " + python_error, true);
                } catch (const c10::Error&) {
                    throw;
                } catch (const std::bad_alloc&) {
                    throw;
                } catch (const std::exception& e) {
                    throw CaptureFailure(FailureStage::STORE,
                                         batch_stage ? FailureDisposition::OPERATIONAL : FailureDisposition::FATAL,
                                         "failed to admit TorchSpec hidden-state batch [" + chunk_id + "]: " + e.what());
                } catch (...) {
                    throw CaptureFailure(FailureStage::STORE,
                                         batch_stage ? FailureDisposition::OPERATIONAL : FailureDisposition::FATAL,
                                         "failed to admit TorchSpec hidden-state batch [" + chunk_id
                                             + "] with an unknown exception");
                }

                if (!task.has_receipts && fatal_failed_.load(std::memory_order_acquire)) {
                    return;
                }
                // A malformed reply is not the host store's documented acceptance receipt.
                const auto disposition = batch_stage ? FailureDisposition::HARD_CONTRACT : FailureDisposition::FATAL;
                const auto context = "invalid capture store put_batch() metadata for batch [" + chunk_id + "]";
                const auto status = perform(FailureStage::STORE, disposition, context.c_str(), [&]() -> absl::Status {
                    if (!py::isinstance<py::list>(acceptance) || py::len(acceptance) != static_cast<py::ssize_t>(chunk_count)) {
                        return absl::InvalidArgumentError("expected one accepted metadata item per chunk request");
                    }
                    const auto metadata = acceptance.cast<py::list>();
                    // Eagle returns positional metadata, not echoed keys/IDs.
                    const std::pair<const char*, const py::list*> fields[] = {
                        {"hidden_states", &batch_hidden_states}, {"input_ids", &batch_input_ids},
                        {"last_hidden_states", &batch_last_hidden_states},
                        {"hidden_states_scale", hidden_states_scale.defined() ? &batch_hidden_states_scale : nullptr}};
                    for (int64_t i = 0; i < chunk_count; ++i) {
                        const auto item_context = [&]() {
                            return "key=" + batch_keys[i].cast<std::string>() + ", request_id="
                                   + std::to_string(task.ids[chunk_begin + i]);
                        };
                        if (!py::isinstance<py::dict>(metadata[i])) {
                            return absl::InvalidArgumentError("accepted metadata must be a dict for " + item_context());
                        }
                        const auto item = metadata[i].cast<py::dict>();
                        if (!item.contains("shapes") || !item.contains("dtypes")
                            || !py::isinstance<py::dict>(item["shapes"]) || !py::isinstance<py::dict>(item["dtypes"])) {
                            return absl::InvalidArgumentError("accepted metadata needs shapes/dtypes dicts for " + item_context());
                        }
                        if (mixed) {
                            const auto expected = mixed->receipts[mixed->lengths[i]].cast<py::dict>();
                            if (!item["shapes"].equal(expected["shapes"]) || !item["dtypes"].equal(expected["dtypes"])) {
                                return absl::InvalidArgumentError("accepted wire metadata mismatch for " + item_context());
                            }
                        } else {
                            const auto shapes = item["shapes"].cast<py::dict>();
                            const auto dtypes = item["dtypes"].cast<py::dict>();
                            for (const auto& [name, tensors] : fields) {
                                if (!tensors) {
                                    continue;
                                }
                                const py::object tensor = (*tensors)[i];
                                if (!shapes.contains(name) || !dtypes.contains(name)
                                    || !py::object(shapes[name]).equal(py::object(tensor.attr("shape")))
                                    || !py::object(dtypes[name]).equal(py::object(tensor.attr("dtype")))) {
                                    return absl::InvalidArgumentError("accepted metadata mismatch for " + item_context() + ", " + name);
                                }
                            }
                        }
                        if (task.has_receipts && !read_file_result(i, item, true)) {
                            return absl::InvalidArgumentError("invalid file publication receipt for " + item_context());
                        }
                    }
                    return absl::OkStatus();
                });
                if (!status.ok()) {
                    finish_failure(context + ": " + std::string(status.message()), FailureStage::STORE, disposition,
                                   /*message_classified=*/true);
                    return;
                }
                if (task.has_receipts && fatal_failed_.load(std::memory_order_acquire)) {
                    return;
                }
                metrics.store_put_latency_us += autil::TimeUtility::currentTimeInMicroSeconds() - store_put_start_us;
                store_put_latency_completed  = true;
                admit_scope.reset();

                batch_stage.reset();
                const bool flush_succeeded = perform(FailureStage::STORE,
                                                     FailureDisposition::OPERATIONAL,
                                                     ("TorchSpec hidden-state store flush failed for batch [" + chunk_id
                                                      + "]").c_str(),
                                                     [&]() {
                                                         try {
                                                             return flushStore();
                                                         } catch (...) {
                                                             task.completion_retry_after =
                                                                 std::chrono::steady_clock::now()
                                                                 + std::chrono::milliseconds(std::min<int64_t>(
                                                                     limits_.poll_interval_ms, 60000));
                                                             throw;
                                                         }
                                                     });
                if (fatal_failed_.load(std::memory_order_acquire)) {
                    return;
                }
                if (trace_mark_) {
                    markTrace("publisher.flush_return", batch_keys, traceTimeNs());
                }
                task.store_flushed = true;
                if (!flush_succeeded) {
                    // observeAsyncErrors already recorded each failure, including its diagnostic.
                    record_failed_publish();
                    return;
                }
                batch_stage = FailureStage::STORE;
                flushed_request_count += chunk_count;
                flushed_token_count += token_offset - chunk_token_offset;
                // No host lease is reused until this chunk has completely drained.
                // Keep all source/payload ownership and quota until processTask fences.
                chunk_begin += chunk_count;
            }
        } catch (const CaptureFailure& caught) {
            const auto failure = caught.classified(*this, batch_stage.has_value());
            finish_failure(failure.what(), failure.failureStage(), failure.failureDisposition(), failure.messageClassified());
            return;
        } catch (const py::error_already_set& error) {
            const auto failure = CaptureFailure::fromPython(*this, batch_stage.value_or(FailureStage::STORE),
                                                            FailureDisposition::OPERATIONAL, error, batch_stage.has_value());
            finish_failure(failure.what(), failure.failureStage(), failure.failureDisposition(), true);
            return;
        } catch (const c10::OutOfMemoryError& e) {
            fail_allocation(e);
            return;
        } catch (const c10::Error&) {
            throw;
        } catch (const std::bad_alloc& e) {
            fail_allocation(e);
            return;
        } catch (const std::exception& e) {
            finish_failure(std::string("unexpected hidden-state publisher failure: ") + e.what(),
                           FailureStage::PREPARE,
                           FailureDisposition::OPERATIONAL);
            return;
        } catch (...) {
            finish_failure("unexpected hidden-state publisher failure with an unknown exception",
                           FailureStage::PREPARE,
                           FailureDisposition::OPERATIONAL);
            return;
        }
    }

    metrics.publish_latency_us = autil::TimeUtility::currentTimeInMicroSeconds() - publish_start_us;
    recordPublish(/*success=*/true, metrics);
    task.succeeded = true;
}

bool HiddenStateCapturePublisher::trySubmit(torch::Tensor        packed_hidden_states,
                                            const torch::Tensor& input_ids,
                                            const torch::Tensor& input_lengths,
                                            const torch::Tensor& request_ids,
                                            int64_t              expected_rows,
                                            const std::string&   layout_context,
                                            bool&                strict_file_backpressure) {
    strict_file_backpressure = false;
    if (!owner_ || !capture_enabled_.load(std::memory_order_acquire)) {
        return false;
    }
    enum class SubmitPhase { OTHER, HOST_SNAPSHOT, PRODUCER_EVENT };
    auto phase = SubmitPhase::OTHER;
    try {
        if (!packed_hidden_states.defined()) {
            return rejectLayout(layout_context + " is undefined");
        }
        const auto layout_error =
            validatePackedLayout(packed_hidden_states, expected_rows, packed_hidden_states.device(), layout_context);
        if (!layout_error.empty()) {
            return rejectLayout(layout_error);
        }
        if (!request_ids.defined() || !request_ids.device().is_cpu() || request_ids.scalar_type() != torch::kInt64
            || request_ids.dim() != 1 || request_ids.numel() == 0 || request_ids.layout() != torch::kStrided) {
            return rejectFailure("invalid capture request metadata: CPU int64 strided ids required",
                                 FailureStage::PREPARE,
                                 FailureDisposition::OPERATIONAL);
        }
        // Admission never performs a device-to-host wait. The gatherer keeps
        // these metadata tensors on CPU; if a caller violates that contract we
        // drop only capture and preserve the canonical response path.
        if (!input_ids.defined() || input_ids.dim() != 1 || input_ids.numel() != expected_rows
            || (input_ids.scalar_type() != torch::kInt32 && input_ids.scalar_type() != torch::kInt64)
            || input_ids.layout() != torch::kStrided || !input_lengths.defined() || input_lengths.dim() != 1
            || !input_lengths.device().is_cpu() || input_lengths.layout() != torch::kStrided
            || input_lengths.scalar_type() != torch::kInt32 || input_lengths.numel() != request_ids.numel()) {
            return rejectFailure(
                "capture submit requires CPU int32 lengths, CPU int64 request ids and aligned input ids",
                FailureStage::PREPARE,
                FailureDisposition::REQUEST_ERROR);
        }

        const bool pinned_lengths = input_lengths.is_pinned();
        phase = SubmitPhase::HOST_SNAPSHOT;
        auto task       = std::make_shared<PublishTask>();
        task->packed    = std::move(packed_hidden_states);
        task->input_ids = input_ids.device().is_cpu() ? input_ids.clone().contiguous() : input_ids;
        // Pinned lengths may be the destination of an outstanding producer D2H
        // copy. Do not clone/read them on CPU before the ready event is fenced.
        task->input_lengths = pinned_lengths ? input_lengths : input_lengths.clone().contiguous();
        task->request_ids   = request_ids.clone().contiguous();

        task->ids.reserve(task->request_ids.numel());
        std::unordered_set<int64_t> seen_request_ids;
        for (int64_t i = 0; i < task->request_ids.numel(); ++i) {
            const int64_t request_id = task->request_ids.data_ptr<int64_t>()[i];
            if (request_id < 0) {
                return rejectRequest("capture request id must be non-negative, got " + std::to_string(request_id));
            }
            if (!seen_request_ids.insert(request_id).second) {
                return rejectDuplicateRequest(request_id);
            }
            task->ids.push_back(request_id);
        }
        if (!task->input_ids.device().is_cpu() && task->input_ids.device() != task->packed.device()) {
            return rejectFailure("capture submit metadata does not cover the packed hidden rows",
                                 FailureStage::PREPARE,
                                 FailureDisposition::REQUEST_ERROR);
        }

        phase = SubmitPhase::OTHER;
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (stopping_ || !capture_enabled_.load(std::memory_order_acquire)) {
            return false;
        }
        int64_t rows = 0;
        for (const auto id : task->ids) {
            const auto entry = reservations_.find(id);
            if (entry == reservations_.end() || entry->second.submitted
                || entry->second.tokens > expected_rows - rows) {
                return false;
            }
            rows += entry->second.tokens;
            task->quota_bytes += entry->second.bytes;
        }
        if (rows != expected_rows) {
            return false;
        }
        int64_t estimated_bytes = 0;
        int64_t store_bytes     = 0;
        int64_t source_bytes    = 0;
        // Storage sizes are host metadata: no device wait. A view into an
        // oversized backing allocation must not silently bypass the byte cap.
        if (!payloadBytes(rows, estimated_bytes, &store_bytes, task->ids.size()) || !retainedBytes(*task, source_bytes)
            || source_bytes > limits_.max_inflight_bytes - store_bytes) {
            return false;
        }
        const auto extra = std::max<int64_t>(0, source_bytes + store_bytes - task->quota_bytes);
        if (extra > limits_.max_inflight_bytes - reserved_bytes_) {
            return false;
        }
#if USING_CUDA || USING_ROCM
        if (!task->packed.device().is_cpu()) {
            phase = SubmitPhase::PRODUCER_EVENT;
            c10::DeviceGuard            guard(task->packed.device());
            c10::impl::VirtualGuardImpl impl(task->packed.device().type());
            task->producer_stream = impl.getStream(task->packed.device());
            task->ready           = runtimeTryCreateEvent();
            if (!task->ready) {
                return false;
            }
            phase = SubmitPhase::OTHER;
        }
#else
        if (!task->packed.device().is_cpu()) {
            return false;
        }
#endif
        task->dropped = pending_.size() >= static_cast<size_t>(limits_.max_pending_batches);
        if (!task->dropped) {
            try {
                pending_.push_back(task);
                if (trace_enabled_) {
                    task->submit_ns = traceTimeNs();
                    task->submit_tid = gettid();
                }
            } catch (const std::bad_alloc&) {
                task->dropped = true;
            }
        }
        if (task->dropped) {
            // A full queue or failed deque allocation still needs the producer fence.
            cleanup_requested_ = true;
        }
        // Commit under the same lock as validation, after all allocating operations.
        reservations_.at(task->ids.front()).bytes += extra;
        reserved_bytes_ += extra;
        task->quota_bytes += extra;
        for (const auto request_id : task->ids) {
            auto& reservation     = reservations_.at(request_id);
            task->has_receipts |= static_cast<bool>(reservation.receipt);
            reservation.submitted = true;
            reservation.task      = task;
        }
        state_changed_.notify_all();
        strict_file_backpressure = task->dropped && task->has_receipts;
        return !task->dropped;
    } catch (const c10::OutOfMemoryError& error) {
        // Only capture-private host snapshots: no event, queue entry or ledger mutation.
        if (phase == SubmitPhase::HOST_SNAPSHOT && !isFatalCaptureMessage(error.what(), /*batch_allocation=*/true)) {
            return false;
        }
        throw;
    } catch (const c10::Error&) {
        throw;
    } catch (const std::bad_alloc&) {
        if (phase == SubmitPhase::HOST_SNAPSHOT) {
            return false;
        }
        throw;
    } catch (const std::exception& error) {
        if (phase == SubmitPhase::PRODUCER_EVENT) {
            throw;
        }
        return rejectFailure(error.what(), FailureStage::PREPARE, FailureDisposition::OPERATIONAL);
    } catch (...) {
        if (phase == SubmitPhase::PRODUCER_EVENT) {
            throw;
        }
        return rejectFailure(
            "unknown capture submission failure", FailureStage::PREPARE, FailureDisposition::OPERATIONAL);
    }
}

bool HiddenStateCapturePublisher::flushStore(FailureStage stage) {
    if (fatal_failed_.load(std::memory_order_acquire)) {
        return false;
    }
    // FileCaptureStore.put_batch commits inline and never retains payloads, even on a partial failure.
    if (!owner_ || !store_ || store_.is_none() || !file_store_dir_.empty()) {
        return true;
    }
    RTP_LLM_PROFILE_SCOPE("hidden_state_capture.flush");
    {
        RTP_LLM_PROFILE_SCOPE("hidden_state_capture.flush_python");
        // Even for registered futures, a raised MemoryError is ambiguous: Eagle can
        // fail snapshotting _accepted with _draining set, or formatting already retired
        // errors. Neither retry safety nor intact device-error evidence follows.
        store_.attr("flush")();
    }
    return observeAsyncErrors(stage, "after publish flush");
}

void HiddenStateCapturePublisher::releaseLocalPayloads(PublishTask& task) {
    // Local completion permits freeing tensors, not remote source reservations.
    task.payloads.clear();
    task.packed        = torch::Tensor();
    task.input_ids     = torch::Tensor();
    task.input_lengths = torch::Tensor();
    task.request_ids   = torch::Tensor();
    task.ready.reset();
    task.worker_stream.reset();
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (task.has_receipts) {
        settleFileReceiptsLocked(task, false);
    }
    std::vector<int64_t>().swap(task.ids);
    for (auto entry = reservations_.begin(); entry != reservations_.end();) {
        if (entry->second.task.get() == &task && !entry->second.put_attempted) {
            auto released = entry++;
            releaseReservation(released);
        } else {
            ++entry;
        }
    }
}

void HiddenStateCapturePublisher::releaseReservation(std::unordered_map<int64_t, Reservation>::iterator entry) {
    reserved_bytes_ -= entry->second.bytes;
    reserved_tokens_ -= entry->second.tokens;
    reservations_.erase(entry);
}

py::dict HiddenStateCapturePublisher::querySourceKeys(const std::vector<std::string>& keys) {
    py::list requested;
    for (const auto& key : keys) {
        requested.append(key);
    }
    auto result = store_.attr("query_keys")(requested);
    if (!py::isinstance<py::dict>(result) || py::len(result) != requested.size()) {
        throw CaptureFailure(FailureStage::STORE,
                             FailureDisposition::HARD_CONTRACT,
                             "query_keys returned an incomplete source manifest");
    }
    auto states = result.cast<py::dict>();
    // Validate the whole answer before changing any ledger entry. Error codes,
    // missing entries and malformed answers are never proof of absence.
    for (const auto& key : requested) {
        if (!states.contains(key) || !py::isinstance<py::bool_>(states[key])) {
            throw CaptureFailure(FailureStage::STORE,
                                 FailureDisposition::HARD_CONTRACT,
                                 "query_keys must return strict booleans for every source key");
        }
    }
    return states;
}

bool HiddenStateCapturePublisher::pollSourceKeys(void (*before_first_key_copy)()) {
    if (fatal_failed_.load(std::memory_order_acquire)) {
        return true;
    }
    std::vector<std::shared_ptr<PublishTask>> completing;
    const auto now = std::chrono::steady_clock::now();
    try {
        std::lock_guard<std::mutex> lock(state_mutex_);
        for (const auto& entry : reservations_) {
            const auto& task = entry.second.task;
            // Never run queued publication here. Retry completion once per task.
            // After stopping, leave started tasks to the post-join drain/quarantine;
            // unstarted queue-dropped tasks still need their original local fence.
            if (task && !task->local_complete
                && ((!task->cleanup_started && task->dropped)
                    || (!stopping_ && task->cleanup_started && now >= task->completion_retry_after))
                && std::find(completing.begin(), completing.end(), task) == completing.end()) {
                completing.push_back(task);
            }
        }
    } catch (const std::bad_alloc&) {
        return false;
    }
    for (const auto& task : completing) {
        if (fatal_failed_.load(std::memory_order_acquire)) {
            return true;
        }
        processTask(task);
    }
    if (!file_store_dir_.empty() || fatal_failed_.load(std::memory_order_acquire)) {
        return true;
    }

    struct Candidate {
        int64_t                  id;
        uint64_t                 generation;
        std::vector<std::string> keys;
        std::string              request_key;
        std::shared_ptr<PutAttempt> attempt;
    };
    std::vector<Candidate>   candidates;
    std::vector<std::string> keys;
    try {
        std::lock_guard<std::mutex> lock(state_mutex_);
        for (const auto& entry : reservations_) {
            const auto& reservation = entry.second;
            if (reservation.put_attempted && reservation.task && reservation.task->local_complete
                && reservation.task->store_flushed) {
                candidates.push_back({entry.first, reservation.generation, reservation.keys, reservation.base_key,
                                      reservation.put_attempted});
                if (before_first_key_copy && candidates.size() == 1) {
                    before_first_key_copy();
                }
                keys.insert(keys.end(), reservation.keys.begin(), reservation.keys.end());
                keys.push_back(reservation.base_key + "_abandoned");
            }
        }
    } catch (const std::bad_alloc&) {
        return false;
    }
    if (candidates.empty()) {
        return true;
    }
    py::gil_scoped_acquire gil;
    bool reading_manifest = true;
    try {

        if (fatal_failed_.load(std::memory_order_acquire)) {
            return true;
        }
        const auto states = querySourceKeys(keys);
        reading_manifest = false;  // Do not lose collision evidence while inspecting a returned manifest.
        // Inspect the whole chunk before acting on any same-name waiver. An incompatible
        // payload proves a collision, not that our PUT wrote nothing. Retain that evidence
        // even if the foreign payload disappears before the marker arrives.
        for (const auto& candidate : candidates) {
            if (states[py::str(candidate.request_key + "_tgt")].cast<bool>()
                || (capture_dtype_ != HiddenStateCaptureDtype::FP8_E4M3
                    && states[py::str(candidate.request_key + "_hss")].cast<bool>())) {
                candidate.attempt->foreign_source_seen = true;
            }
        }
        for (const auto& candidate : candidates) {
            if (fatal_failed_.load(std::memory_order_acquire)) {
                break;
            }
            try {
                bool releasable = false;
                if (states[py::str(candidate.request_key + "_abandoned")].cast<bool>()) {
                    if (candidate.attempt->foreign_source_seen) {
                        continue;
                    }
                    // Only an explicit delivery waiver authorizes producer deletion,
                    // after local fences and native PUT drain. Clear marker-only
                    // remnants too; missing payload alone must not skip reclamation.
                    auto reclaimed = store_.attr("reclaim_abandoned_capture")(candidate.request_key);
                    if (!py::isinstance<py::bool_>(reclaimed)) {
                        throw std::runtime_error("reclaim_abandoned_capture must return a strict boolean");
                    }
                    releasable = reclaimed.cast<bool>();
                } else {
                    releasable = !candidate.keys.empty()
                                 && std::all_of(candidate.keys.begin(), candidate.keys.end(), [&](const auto& key) {
                                        return !states[py::str(key)].cast<bool>();
                                    });
                }
                if (fatal_failed_.load(std::memory_order_acquire)) {
                    return true;
                }
                if (releasable) {
                    std::lock_guard<std::mutex> lock(state_mutex_);
                    const auto                  entry = reservations_.find(candidate.id);
                    if (entry != reservations_.end() && entry->second.generation == candidate.generation) {
                        releaseReservation(entry);
                    }
                }
            } catch (const py::error_already_set& error) {
                // Eagle removes the waiver last. Even after partial deletion a fresh
                // manifest is sufficient to retry; this exception releases nothing.
                completeFailure(error, FailureStage::STORE, "abandoned capture cleanup; request quota retained",
                                /*allow_allocation=*/true);
            } catch (const c10::Error&) {
                throw;
            } catch (const std::bad_alloc&) {
                throw;
            } catch (const std::exception& error) {
                if (isFatalCaptureMessage(error.what())) {
                    throw;
                }
                completeFailure(error.what(), FailureStage::STORE, FailureDisposition::OPERATIONAL,
                                "abandoned capture cleanup; request quota retained");
            }
        }
    } catch (const py::error_already_set& error) {
        completeFailure(error, FailureStage::STORE, "source cleanup query; quota retained", reading_manifest);
    } catch (const c10::OutOfMemoryError& error) {
        if (reading_manifest && !isFatalCaptureMessage(error.what(), /*batch_allocation=*/true)) {
            return false;
        }
        completeFailure(error.what(), FailureStage::STORE, FailureDisposition::FATAL, "source cleanup query");
    } catch (const c10::Error& error) {
        completeFailure(error.what(), FailureStage::STORE, FailureDisposition::FATAL, "source cleanup query");
    } catch (const std::bad_alloc& error) {
        if (reading_manifest) {
            return false;
        }
        completeFailure(error.what(), FailureStage::STORE, FailureDisposition::FATAL, "source cleanup query");
    } catch (const std::exception& error) {
        // Even a malformed query response is unknown cleanup state. Keep all
        // reservations and retry; never delete source keys on the producer.
        completeFailure(error.what(),
                        FailureStage::STORE,
                        FailureDisposition::OPERATIONAL,
                        "source cleanup query; quota retained");
    }
    state_changed_.notify_all();
    return true;
}

void HiddenStateCapturePublisher::abandonFileReceiptsLocked() noexcept {
    for (auto& entry : reservations_) {
        if (!active_file_task_ || entry.second.task != active_file_task_) {
            entry.second.receipt.reset();  // broken_promise: publication is unconfirmed.
        }
    }
}

void HiddenStateCapturePublisher::settleFileReceiptsLocked(PublishTask& task, bool fatal) {
    for (size_t i = 0; i < task.ids.size(); ++i) {
        auto receipt = std::move(reservations_.at(task.ids[i]).receipt);
        if (!receipt) {
            continue;
        }
        // Fatal is owner health, not evidence about a particular link.
        FileCaptureResult result = task.dropped ? FileCaptureResult::QUEUE_FULL : FileCaptureResult::FAILED;
        if (!task.file_results.empty() && task.file_results[i]) {
            result = std::move(*task.file_results[i]);
        } else if (fatal) {
            result.code = FileCaptureResult::OWNER_FAILED;
        } else if (!task.file_results.empty()) {
            result.code = FileCaptureResult::UNKNOWN;
        }
        result.key_namespace = store_key_namespace_;
        result.request_id = task.ids[i];
        receipt->set_value(std::move(result));
    }
}

// Until put_batch returns, a concurrent fatal cannot know which keys were linked.
void HiddenStateCapturePublisher::retireActiveFileTaskLocked() {
    if (active_file_task_ && fatal_failed_.load(std::memory_order_acquire)) {
        settleFileReceiptsLocked(*active_file_task_, true);
    }
    active_file_task_.reset();
}

void HiddenStateCapturePublisher::quarantineResources() noexcept {
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (quarantine_ && !reservations_.empty()) {
            if (!file_store_dir_.empty()) {
                abandonFileReceiptsLocked();
            }
            quarantined_samples_ = static_cast<int64_t>(reservations_.size());
            quarantined_bytes_   = reserved_bytes_;
            quarantined_tokens_  = reserved_tokens_;
            quarantine_->reservations                          = std::move(reservations_);
            [[maybe_unused]] auto* retained_until_process_exit = quarantine_.release();
            reserved_bytes_                                    = 0;
            reserved_tokens_                                   = 0;
        }
    }
    // release() transfers the live refcount without touching Python, so this
    // emergency path is also safe outside the GIL.
    (void)store_.release();
    (void)trace_mark_.release();
    (void)key_provider_.release();
    (void)quantize_fn_.release();
    (void)file_pack_fn_.release();
    (void)host_buffer_too_small_type_.release();
    try {
        recordQuota(true);
    } catch (...) {
        RTP_LLM_LOG_WARNING("failed to report quarantined capture quota");
    }
}

void HiddenStateCapturePublisher::processTask(const std::shared_ptr<PublishTask>& task) {
    // Fatal owners retain unknown work without any further runtime/store cleanup.
    // The worker still consumes queue references so poll/stop can reach idle.
    if (task->local_complete || fatal_failed_.load(std::memory_order_acquire)) {
        return;
    }
    at::ThreadLocalStateGuard thread_state(task->thread_state);
    // Preserve dispatch TLS, but never let worker scopes retain Kineto events
    // beyond the producer's profiler stop, which can free their backing buffer.
    at::DisableRecordFunctionGuard record_function_guard;
    bool                      local_safe = false;
    const bool                first_attempt = !task->cleanup_started;
    task->cleanup_started = true;
    try {
        c10::DeviceGuard                device_guard(task->packed.device());
        std::optional<c10::StreamGuard> stream_guard;
        if (!task->packed.device().is_cpu()) {
            if (!task->worker_stream) {
                c10::impl::VirtualGuardImpl impl(task->packed.device().type());
                task->worker_stream = impl.getStreamFromGlobalPool(task->packed.device(), false);
                // Pool streams can wrap around while a producer still uses one.
                // Never serialize exporter work back onto the serving stream.
                if (task->producer_stream && *task->worker_stream == *task->producer_stream) {
                    task->worker_stream = impl.getStreamFromGlobalPool(task->packed.device(), false);
                }
            }
            stream_guard.emplace(*task->worker_stream);
        }
        if (task->ready && !task->local_fenced) {
#if USING_CUDA || USING_ROCM
            if (isCaptureRuntimeDevice(task->ready->device_type())) {
                checkDeviceOperation(task->ready->device_index(), DeviceRuntimeOperation::EVENT_WAIT, [&] {
#if USING_CUDA
                    return cudaEventSynchronize(static_cast<cudaEvent_t>(task->ready->eventId()));
#else
                    return hipEventSynchronize(static_cast<hipEvent_t>(task->ready->eventId()));
#endif
                });
            } else
#endif
            {
                task->ready->synchronize();
            }
        }
        if (trace_enabled_ && first_attempt) {
            task->producer_ready_ns = traceTimeNs();
        }
        if (fatal_failed_.load(std::memory_order_acquire)) {
            return;
        }
        // Completion retries must never PUT again, even after an operational failure.
        if (first_attempt && !task->dropped && capture_enabled_.load(std::memory_order_acquire)) {
            try {
                publishOnWorker(*task);
            } catch (const c10::Error& error) {
                completeFailure(error.what(), FailureStage::STORE, FailureDisposition::FATAL, "capture worker");
            } catch (const std::bad_alloc& error) {
                completeFailure(error.what(), FailureStage::STORE, FailureDisposition::FATAL, "capture worker");
            } catch (const std::exception& error) {
                completeFailure(error.what(), FailureStage::STORE, FailureDisposition::OPERATIONAL, "capture worker");
            } catch (...) {
                completeFailure("unknown capture worker failure",
                                FailureStage::STORE,
                                FailureDisposition::OPERATIONAL,
                                "capture worker");
            }
        }
        if (fatal_failed_.load(std::memory_order_acquire)) {
            return;
        }
        // A failed publication flush is already this task's drain attempt.
        // Do not repeat it in the same invocation, even if that call was slow.
        if (task->store_attempted && !task->store_flushed
            && (!first_attempt || task->completion_retry_after == std::chrono::steady_clock::time_point{})) {
            py::gil_scoped_acquire gil;
            try {
                (void)flushStore();
                if (fatal_failed_.load(std::memory_order_acquire)) {
                    return;
                }
                task->store_flushed = true;
            } catch (const py::error_already_set& error) {
                completeFailure(error, FailureStage::STORE,
                                "failed PUT drain; retaining payload and quota for completion retry");
            } catch (const c10::Error&) {
                throw;
            } catch (const std::bad_alloc&) {
                throw;
            } catch (const std::exception& error) {
                completeFailure(error.what(),
                                FailureStage::STORE,
                                FailureDisposition::OPERATIONAL,
                                "failed PUT drain; retaining payload and quota for completion retry");
            }
        }
        if (fatal_failed_.load(std::memory_order_acquire)) {
            return;
        }
        if (task->worker_stream && !task->local_fenced) {
            // PUT stages device work before returning; flush only drains accepted
            // futures. Completion-only retries cannot invalidate this local fence.
#if USING_CUDA || USING_ROCM
            if (isCaptureRuntimeDevice(task->worker_stream->device_type())) {
                checkDeviceOperation(task->worker_stream->device_index(), DeviceRuntimeOperation::STREAM_WAIT, [&] {
#if USING_CUDA
                    return cudaStreamSynchronize(c10::cuda::CUDAStream(*task->worker_stream).stream());
#else
                    return hipStreamSynchronize(
                        c10::hip::HIPStream(c10::hip::HIPStream::UNCHECKED, *task->worker_stream).stream());
#endif
                });
            } else
#endif
            {
                task->worker_stream->synchronize();
            }
        }
        if (fatal_failed_.load(std::memory_order_acquire)) {
            return;
        }
#if USING_CUDA || USING_ROCM
        if (file_store_dir_.empty() && !task->local_fenced && task->store_attempted && !task->succeeded
            && (put_batch_capacity_ == 0 || isCaptureRuntimeDevice(task->packed.device().type()))) {
            // GPU Direct stages on the store's setup device, even for a CPU source.
            const int device = put_batch_capacity_ == 0 ? local_rank_ : task->packed.device().index();
            checkDeviceOperation(device, DeviceRuntimeOperation::DEVICE_WAIT, [] {
#if USING_CUDA
                return cudaDeviceSynchronize();
#else
                return hipDeviceSynchronize();
#endif
            });
        }
#endif
        if (fatal_failed_.load(std::memory_order_acquire)) {
            return;
        }
        task->local_fenced = true;
        local_safe         = !task->store_attempted || task->store_flushed;
    } catch (const CaptureFailure& failure) {
        completeFailure(
            failure.what(), failure.failureStage(), failure.failureDisposition(), "capture worker event wait",
            failure.messageClassified());
    } catch (const std::exception& error) {
        completeFailure(
            error.what(), FailureStage::STORE, FailureDisposition::FATAL, "capture worker event wait");
    } catch (...) {
        completeFailure("unknown capture worker event failure",
                        FailureStage::STORE,
                        FailureDisposition::FATAL,
                        "capture worker event wait");
    }

    if (fatal_failed_.load(std::memory_order_acquire)) {
        return;
    }
    task->local_complete = local_safe;
    if (task->store_attempted) {
        put_completion_pending_ = !local_safe;
    }
    if (local_safe) {
        releaseLocalPayloads(*task);
    } else {
        // Measure from completion, not entry: a slow failure must not retry on
        // the same worker turn, and newly queued tasks must not advance this deadline.
        task->completion_retry_after = std::chrono::steady_clock::now()
                                       + std::chrono::milliseconds(std::min<int64_t>(limits_.poll_interval_ms, 60000));
    }
    state_changed_.notify_all();
}

void HiddenStateCapturePublisher::workerLoop() noexcept {
    const auto report_failure = [this](const char* message) noexcept {
        latchFatal(message);
        try {
            completeFailure(message, FailureStage::SHUTDOWN, FailureDisposition::FATAL, "capture worker loop");
        } catch (...) {
            RTP_LLM_LOG_ERROR("capture worker failed while reporting sticky owner failure");
        }
    };
    try {
        // Initialization and idle polling must not record exporter callbacks either.
        // processTask still needs its own guard after restoring producer TLS.
        at::DisableRecordFunctionGuard record_function_guard;
        {
            // Python exception formatting/destruction must also stay under the GIL.
            py::gil_scoped_acquire gil;
            try {
                initialize(local_rank_);
            } catch (const py::error_already_set& error) {
                completeFailure(error, FailureStage::INITIALIZATION, "publisher worker initialization");
            }
        }
        recordQuota();
        const auto poll_interval = std::chrono::milliseconds(std::min<int64_t>(limits_.poll_interval_ms, 60000));
        std::optional<std::chrono::steady_clock::time_point> poll_retry_after;
        for (;;) {
            std::shared_ptr<PublishTask> task;
            {
                std::unique_lock<std::mutex> lock(state_mutex_);
                retireActiveFileTaskLocked();
                worker_active_ = false;
                state_changed_.notify_all();
                state_changed_.wait_until(lock,
                                          poll_retry_after.value_or(std::chrono::steady_clock::now() + poll_interval),
                                          [this] { return stopping_ || cleanup_requested_ || !pending_.empty(); });
                const bool cleanup_requested = std::exchange(cleanup_requested_, false);
                if (!pending_.empty()) {
                    task = std::move(pending_.front());
                    pending_.pop_front();
                    if (task->has_receipts) {
                        active_file_task_ = task;
                    }
                    if (trace_enabled_) {
                        task->dequeue_ns = traceTimeNs();
                    }
                } else if (stopping_ && !cleanup_requested) {
                    break;
                }
                worker_active_ = true;
            }
            if (task) {
                processTask(task);
            }
            if (!poll_retry_after || std::chrono::steady_clock::now() >= *poll_retry_after) {
                if (pollSourceKeys()) {
                    poll_retry_after.reset();
                } else {
                    poll_retry_after = std::chrono::steady_clock::now() + poll_interval;
                }
            }
            recordQuota();
        }
        pollSourceKeys();
        recordQuota();
    } catch (const std::exception& error) {
        report_failure(error.what());
    } catch (...) {
        report_failure("unknown capture worker loop failure");
    }
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        retireActiveFileTaskLocked();
        worker_active_   = false;
        worker_finished_ = true;
    }
    state_changed_.notify_all();
}

void HiddenStateCapturePublisher::flushAndClose() noexcept {
    // A concurrent closer must not wait on close_mutex_ holding the GIL while
    // the first closer is joining a Python worker.
    std::optional<py::gil_scoped_release> release;
    if (Py_IsInitialized() && PyGILState_Check()) {
        release.emplace();
    }
    std::lock_guard<std::mutex> close_lock(close_mutex_);
    const bool fatal_at_shutdown = fatal_failed_.load(std::memory_order_acquire);
    try {
        auto stop_worker = [this] {
            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                stopping_ = true;
                if (!file_store_dir_.empty()) {
                    for (auto& entry : reservations_) {
                        if (auto& receipt = entry.second.receipt; receipt && !entry.second.submitted) {
                            receipt->set_value(FileCaptureResult::STOPPED);
                            receipt.reset();
                        }
                    }
                }
            }
            state_changed_.notify_all();
            if (worker_.joinable()) {
                worker_.join();
            }
        };

        if (Py_IsInitialized() && PyGILState_Check()) {
            py::gil_scoped_release release;
            stop_worker();
        } else {
            stop_worker();
        }

        capture_enabled_.store(false, std::memory_order_release);
        if (quarantined_samples_ > 0 || fatal_at_shutdown || fatal_failed_.load(std::memory_order_acquire)) {
            quarantineResources();
            return;
        }
        if (Py_IsInitialized()) {
            py::gil_scoped_acquire gil;
            bool                   drained = false;
            if (store_ && !store_.is_none()) {
                try {
                    (void)flushStore(FailureStage::SHUTDOWN);
                    // Operational completion errors do not undo native drain.
                    // Fatal observation, including a returned error list, does.
                    drained = !fatal_failed_.load(std::memory_order_acquire);
                } catch (const py::error_already_set& error) {
                    drained = false;
                    completeFailure(error, FailureStage::SHUTDOWN, "publisher shutdown flush");
                } catch (const c10::Error& error) {
                    drained = false;
                    completeFailure(
                        error.what(), FailureStage::SHUTDOWN, FailureDisposition::FATAL, "publisher shutdown flush");
                } catch (const std::bad_alloc& error) {
                    drained = false;
                    completeFailure(
                        error.what(), FailureStage::SHUTDOWN, FailureDisposition::FATAL, "publisher shutdown flush");
                } catch (const std::exception& error) {
                    drained = false;
                    completeFailure(error.what(),
                                    FailureStage::SHUTDOWN,
                                    FailureDisposition::OPERATIONAL,
                                    "publisher shutdown flush");
                }
                if (fatal_failed_.load(std::memory_order_acquire)) {
                    quarantineResources();
                    return;
                }
                if (drained) {
                    // Recover a prior failed flush only when the worker already
                    // fenced local device work. Remote ownership is checked below.
                    std::vector<std::shared_ptr<PublishTask>> completed;
                    {
                        std::lock_guard<std::mutex> lock(state_mutex_);
                        for (const auto& entry : reservations_) {
                            const auto& task = entry.second.task;
                            if (task && task->local_fenced && !task->local_complete
                                && std::find(completed.begin(), completed.end(), task) == completed.end()) {
                                completed.push_back(task);
                            }
                        }
                    }
                    for (const auto& task : completed) {
                        if (fatal_failed_.load(std::memory_order_acquire)) {
                            quarantineResources();
                            return;
                        }
                        task->store_flushed  = true;
                        task->local_complete = true;
                        releaseLocalPayloads(*task);
                    }
                }
                // A successful local flush is not evidence that the consumer has
                // removed its source keys. Check before close can tear down store
                // ownership, and retain even locally complete published requests.
                pollSourceKeys();
                if (fatal_failed_.load(std::memory_order_acquire)) {
                    quarantineResources();
                    return;
                }
                bool unresolved_source = false;
                {
                    std::lock_guard<std::mutex> lock(state_mutex_);
                    for (const auto& entry : reservations_) {
                        const auto& reservation = entry.second;
                        unresolved_source = unresolved_source || reservation.put_attempted
                                            || (reservation.task && !reservation.task->local_complete);
                    }
                }
                if (unresolved_source) {
                    quarantineResources();
                    RTP_LLM_LOG_WARNING("capture shutdown retains unconsumed source keys or unresolved local work");
                    return;
                }
                if (fatal_failed_.load(std::memory_order_acquire)) {
                    quarantineResources();
                    return;
                }
                try {
                    if (file_store_dir_.empty()) {
                        store_.attr("close")();
                    }
                } catch (const py::error_already_set& error) {
                    drained = false;
                    completeFailure(error, FailureStage::SHUTDOWN, "publisher shutdown close");
                } catch (const c10::Error& error) {
                    drained = false;
                    completeFailure(
                        error.what(), FailureStage::SHUTDOWN, FailureDisposition::FATAL, "publisher shutdown close");
                } catch (const std::bad_alloc& error) {
                    drained = false;
                    completeFailure(
                        error.what(), FailureStage::SHUTDOWN, FailureDisposition::FATAL, "publisher shutdown close");
                } catch (const std::exception& error) {
                    drained = false;
                    completeFailure(error.what(),
                                    FailureStage::SHUTDOWN,
                                    FailureDisposition::OPERATIONAL,
                                    "publisher shutdown close");
                }
            }
            if (fatal_failed_.load(std::memory_order_acquire)) {
                quarantineResources();
                return;
            }
            bool unresolved = false;
            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                for (const auto& entry : reservations_) {
                    const auto& task = entry.second.task;
                    unresolved = unresolved || (task && !task->local_complete);
                }
            }
            if (unresolved) {
                // A failed fence/flush gives no safe lifetime endpoint. This
                // bounded quarantine intentionally survives the publisher.
                // Admission is already stopped, so it cannot grow unboundedly.
                quarantineResources();
                RTP_LLM_LOG_ERROR("capture shutdown quarantined unresolved payloads and store ownership; "
                                  "drained=%d",
                                  drained);
            } else {
                {
                    std::lock_guard<std::mutex> lock(state_mutex_);
                    reservations_.clear();
                    reserved_bytes_  = 0;
                    reserved_tokens_ = 0;
                }
                trace_mark_ = py::object();
                store_ = py::object();
                quantize_fn_     = py::object();
                file_pack_fn_    = py::object();
                host_buffer_too_small_type_ = py::object();
                key_provider_ = py::object();
            }
        } else if (!file_store_dir_.empty()) {
            quarantineResources();  // No interpreter to confirm or safely retire remaining work.
        }
        recordQuota(true);  // Final post-join state, outside state_mutex_ and any store operation.

    } catch (const std::exception& error) {
        latchFatal(error.what());
        quarantineResources();
        RTP_LLM_LOG_WARNING("hidden-state capture shutdown failed: %s", error.what());
    } catch (...) {
        latchFatal("unknown capture shutdown failure");
        quarantineResources();
        RTP_LLM_LOG_WARNING("hidden-state capture shutdown failed with an unknown exception");
    }
}

}  // namespace rtp_llm
