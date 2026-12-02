// Copyright 2024 The clvk authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <algorithm>

#include "queue_controller.hpp"
#include "queue.hpp"

namespace {

constexpr cl_uint kFirstBatchGrowStep = 5;
constexpr cl_uint kFirstBatchLimitGrowStep = 1;
constexpr cl_uint kFirstBatchUpperLimitMultiplier = 5;
constexpr cl_uint kBatchShrinkStep = 2;
constexpr cl_uint kFirstBatchLimitHitStep = 2;
constexpr cl_uint kFirstBatchLimitDecreaseThreshold = 8;
constexpr cl_uint kFirstBatchLimitResetThreshold = 16;

cl_uint saturating_add(cl_uint value, uint64_t delta, cl_uint limit) {
    return static_cast<cl_uint>(
        std::min<uint64_t>(static_cast<uint64_t>(value) + delta, limit));
}

cl_uint saturating_mul(cl_uint value, cl_uint factor, cl_uint limit) {
    return static_cast<cl_uint>(
        std::min<uint64_t>(static_cast<uint64_t>(value) * factor, limit));
}

cl_uint initial_max_first_cmd_batch_size(cvk_command_queue* queue,
                                         cl_uint max_batch_limit) {
    return std::min(queue->device()->get_max_first_cmd_batch_size(),
                    max_batch_limit);
}

} // namespace

cvk_queue_controller_batch_parameters::cvk_queue_controller_batch_parameters(
    cvk_command_queue* queue)
    : cvk_queue_controller(queue),
      m_max_cmd_batch_size_limit(queue->device()->get_max_cmd_batch_size()),
      m_max_first_cmd_batch_size_limit(
          initial_max_first_cmd_batch_size(queue, m_max_cmd_batch_size_limit)),
      m_max_first_cmd_batch_size_upper_limit(saturating_mul(
          m_max_first_cmd_batch_size_limit, kFirstBatchUpperLimitMultiplier,
          m_max_cmd_batch_size_limit)),
      m_max_first_cmd_batch_size_limit_hit(0), m_last_batch_size(0),
      m_no_batch_in_flight_since_last_flush(false),
      m_executor_idle_since_last_flush(false) {
    [[maybe_unused]] const std::string prefix =
        "clvk-queue_" + std::to_string(reinterpret_cast<uintptr_t>(queue));
    TRACE_CNT_VAR_INIT(max_cmd_batch_size_counter, prefix + "-max_batch_size",
                       queue->track());
    TRACE_CNT_VAR_INIT(max_first_cmd_batch_size_counter,
                       prefix + "-max_first_batch_size", queue->track());
    TRACE_CNT_VAR_INIT(max_first_cmd_batch_size_limit_counter,
                       prefix + "-max_first_batch_size_limit", queue->track());
    TRACE_CNT_VAR_INIT(max_first_cmd_batch_size_limit_hit_counter,
                       prefix + "-max_first_batch_size_limit_hit",
                       queue->track());
    TRACE_CNT_VAR_INIT(last_batch_size_counter, prefix + "-last_batch_size",
                       queue->track());

    update_trace_counter();
}

cl_uint
cvk_queue_controller_batch_parameters::max_first_cmd_batch_size_cap() const {
    return std::min(m_queue->m_max_cmd_batch_size,
                    m_max_first_cmd_batch_size_upper_limit);
}

void cvk_queue_controller_batch_parameters::update_executor_idle_state() {
    if (m_queue->m_executor != nullptr) {
        m_executor_idle_since_last_flush |= m_queue->m_executor->is_idle();
    }
}

void cvk_queue_controller_batch_parameters::update_trace_counter() {
    TRACE_CNT(max_cmd_batch_size_counter, m_queue->m_max_cmd_batch_size);
    TRACE_CNT(max_first_cmd_batch_size_counter,
              m_queue->m_max_first_cmd_batch_size);
    TRACE_CNT(max_first_cmd_batch_size_limit_counter,
              m_max_first_cmd_batch_size_limit);
    TRACE_CNT(max_first_cmd_batch_size_limit_hit_counter,
              m_max_first_cmd_batch_size_limit_hit);
    TRACE_CNT(last_batch_size_counter, m_last_batch_size);
}

void cvk_queue_controller_batch_parameters::adjust_batch_sizes(
    cl_uint batch_size, bool from_flush) {
    auto& max_batch = m_queue->m_max_cmd_batch_size;
    auto& max_first = m_queue->m_max_first_cmd_batch_size;
    uint64_t in_flight = m_queue->m_nb_batch_in_flight.load();

    if (!from_flush && in_flight == 0 && batch_size == max_first &&
        m_last_batch_size == max_first) {
        // Grow first-batch size when the previous batch drained before
        // recording completed.
        cl_uint cap = max_first_cmd_batch_size_cap();
        m_max_first_cmd_batch_size_limit =
            saturating_add(max_first, kFirstBatchLimitGrowStep, cap);
        m_max_first_cmd_batch_size_limit_hit = 0;
        max_first = saturating_add(max_first, kFirstBatchGrowStep, cap);
    } else if (!from_flush && in_flight == 0 && batch_size >= max_batch &&
               max_batch > max_first &&
               max_batch - max_first >= kBatchShrinkStep) {
        // Slightly shrink max_batch if the GPU drained right as it filled.
        max_batch -= kBatchShrinkStep;
    } else if (!from_flush && in_flight >= 2 && batch_size >= max_batch) {
        // Double max_batch mid-burst when batches pile up in flight.
        max_batch = saturating_mul(max_batch, 2, m_max_cmd_batch_size_limit);
    } else if (in_flight > 0 && m_last_batch_size <= max_first &&
               m_executor_idle_since_last_flush) {
        // Shrink first-batch size when starting from idle still keeps GPU busy.
        if (max_first > 0) {
            max_first--;
        }
    }
}

void cvk_queue_controller_batch_parameters::clamp_batch_sizes() {
    auto& max_batch = m_queue->m_max_cmd_batch_size;
    auto& max_first = m_queue->m_max_first_cmd_batch_size;

    max_batch = std::min(max_batch, m_max_cmd_batch_size_limit);

    if (max_first < m_max_first_cmd_batch_size_limit) {
        m_max_first_cmd_batch_size_limit_hit += kFirstBatchLimitHitStep;
        if (m_max_first_cmd_batch_size_limit_hit >
                kFirstBatchLimitDecreaseThreshold &&
            m_max_first_cmd_batch_size_limit > 1) {
            m_max_first_cmd_batch_size_limit_hit = 0;
            m_max_first_cmd_batch_size_limit--;
        } else if (m_max_first_cmd_batch_size_limit_hit >
                       kFirstBatchLimitResetThreshold &&
                   m_max_first_cmd_batch_size_limit == 1) {
            m_max_first_cmd_batch_size_limit_hit = 0;
            m_max_first_cmd_batch_size_limit = initial_max_first_cmd_batch_size(
                m_queue, m_max_cmd_batch_size_limit);
            max_first = m_max_first_cmd_batch_size_limit;
        } else {
            max_first = m_max_first_cmd_batch_size_limit;
        }
    }

    max_first = std::min(max_first, max_first_cmd_batch_size_cap());
}

void cvk_queue_controller_batch_parameters::reset_after_flush(bool had_batch) {
    if (had_batch || m_last_batch_size != 0) {
        update_executor_idle_state();
        if (m_queue->m_executor != nullptr &&
            !m_executor_idle_since_last_flush &&
            m_max_first_cmd_batch_size_limit_hit > 0) {
            m_max_first_cmd_batch_size_limit_hit--;
        }
        uint64_t in_flight = m_queue->m_nb_batch_in_flight.load();
        if (in_flight > 2 && !m_no_batch_in_flight_since_last_flush) {
            m_queue->m_max_cmd_batch_size =
                saturating_add(m_queue->m_max_cmd_batch_size, in_flight,
                               m_max_cmd_batch_size_limit);
        }
    }

    m_last_batch_size = 0;
    m_no_batch_in_flight_since_last_flush = false;
    m_executor_idle_since_last_flush = false;
}

void cvk_queue_controller_batch_parameters::update_after_empty_flush() {
    TRACE_FUNCTION();
    reset_after_flush(false);
    update_trace_counter();
}

void cvk_queue_controller_batch_parameters::
    update_after_end_current_command_batch(cvk_command_batch* cmd_batch,
                                           bool from_flush) {
    TRACE_FUNCTION();
    if (!cmd_batch) {
        if (from_flush) {
            reset_after_flush(false);
        }
        update_trace_counter();
        return;
    }

    update_executor_idle_state();

    cl_uint batch_size = cmd_batch->batch_size();
    if (m_last_batch_size == 0) {
        if (from_flush) {
            reset_after_flush(true);
        } else {
            m_last_batch_size = batch_size;
        }
        update_trace_counter();
        return;
    }

    m_no_batch_in_flight_since_last_flush |= m_queue->m_nb_batch_in_flight == 0;
    adjust_batch_sizes(batch_size, from_flush);

    if (from_flush) {
        reset_after_flush(true);
    } else {
        m_last_batch_size = batch_size;
    }

    clamp_batch_sizes();
    update_trace_counter();
}
