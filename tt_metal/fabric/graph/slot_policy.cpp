// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "slot_policy.hpp"

#include <algorithm>
#include <numeric>
#include <optional>

#include <tt_stl/assert.hpp>

namespace tt::tt_fabric::graph {

namespace slot_policy_detail {  // named: the fabric library builds in unity batches

using Requests = std::vector<SlotRequest>;
using Slots = std::vector<uint32_t>;

uint32_t used(const Slots& slots) { return std::accumulate(slots.begin(), slots.end(), 0u); }

// Raises the channels under their floor a slot at a time, the one with the fewest first: where a router is too short
// for all of the floors, two channels get the same.
void raise_to_floors(const Requests& requests, Slots& slots, uint32_t budget) {
    for (uint32_t left = budget - used(slots); left > 0; --left) {
        std::optional<size_t> lowest;
        for (size_t i = 0; i < requests.size(); ++i) {
            if (slots[i] < requests[i].needs.floor && (!lowest || slots[i] < slots[*lowest])) {
                lowest = i;
            }
        }
        if (!lowest) {
            return;
        }
        ++slots[*lowest];
    }
}

// Hands out what is left, each time to the channel with the least for its target. So no channel passes its target
// before every channel has its own.
void fill(const Requests& requests, Slots& slots, uint32_t budget) {
    uint32_t left = budget - used(slots);
    while (left > 0) {
        std::optional<size_t> next;
        for (size_t i = 0; i < requests.size(); ++i) {
            const auto& needs = requests[i].needs;
            const uint32_t depth = next_depth(needs, slots[i]);
            if (depth - slots[i] <= left && depth <= needs.most &&
                (!next || slots[i] * requests[*next].needs.full_rate < slots[*next] * needs.full_rate)) {
                next = i;
            }
        }
        if (!next) {
            return;
        }
        const uint32_t depth = next_depth(requests[*next].needs, slots[*next]);
        left -= depth - slots[*next];
        slots[*next] = depth;
    }
}

Slots raised_floors(const Requests& requests, uint32_t budget) {
    Slots floors(requests.size(), kMinChannelSlots);
    TT_FATAL(used(floors) <= budget, "fabric graph: {} channels do not fit in {} slots", requests.size(), budget);
    raise_to_floors(requests, floors, budget);
    return floors;
}

bool other_vcs_pay_little(const Requests& requests, uint32_t vc, const Slots& proportional, const Slots& slots) {
    for (size_t i = 0; i < requests.size(); ++i) {
        if (requests[i].vc != vc && !pays_little(slots[i], proportional[i])) {
            return false;
        }
    }
    return true;
}

}  // namespace slot_policy_detail

std::vector<uint32_t> share_in_proportion(const std::vector<SlotRequest>& requests, uint32_t budget) {
    using namespace slot_policy_detail;
    Slots slots = raised_floors(requests, budget);
    fill(requests, slots, budget);
    return slots;
}

std::vector<uint32_t> share_slots(const std::vector<SlotRequest>& requests, uint32_t budget) {
    using namespace slot_policy_detail;
    Slots floors = raised_floors(requests, budget);
    const Slots proportional = share_in_proportion(requests, budget);
    Slots slots = proportional;
    for (size_t i = 0; i < requests.size(); ++i) {
        const auto& needs = requests[i].needs;
        if (!needs.limits_its_vc || slots[i] >= needs.full_rate) {
            continue;
        }
        // its full rate, and for the others of its VC what they tolerate
        Slots deeper = floors;
        for (size_t j = 0; j < requests.size(); ++j) {
            if (requests[j].vc == requests[i].vc) {
                deeper[j] = std::max(deeper[j], j == i ? needs.full_rate : requests[j].needs.tolerable);
            }
        }
        if (used(deeper) > budget) {
            continue;
        }
        Slots filled = deeper;
        fill(requests, filled, budget);
        if (!other_vcs_pay_little(requests, requests[i].vc, proportional, filled)) {
            continue;
        }
        floors = std::move(deeper);
        slots = std::move(filled);
    }
    return slots;
}

}  // namespace tt::tt_fabric::graph
