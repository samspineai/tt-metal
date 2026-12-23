// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The allocation policy: how a router's slots are shared among its channels, given only what each one needs.
//
// - Every channel starts at the protocol's minimum, and those with a higher floor are raised to it together.
// - The rest goes out in proportion to the full-rate depths: each slot to the channel with the least for its own. So
//   channels fall short together, and what is left past the targets is shared the same way, up to each one's most:
//   several flows at once run faster with more, and so do packets smaller than the fabric's largest.
// - Where that leaves a channel that limits its whole VC short, sharing starts instead from its full-rate depth and the
//   depth the VC's other channels tolerate, if the router has the slots for both and the other VCs pay little for it
//   (pays_little). This preference is a choice made here: share_in_proportion is the policy without it.
//
// The result depends only on the needs and their order, so every host sizes a router the same way.

#pragma once

#include <cstdint>
#include <vector>

#include "depth_needs.hpp"

namespace tt::tt_fabric::graph {

// Whether filling another VC's receiver may leave a channel at `slots`: it keeps over two thirds of its proportional
// share. A choice, provisional: only 6 slots of 7 were measured, with the paying VC idle. A share rather than a number
// of slots, so that a router one or two slots shorter, or packets of another size, do not turn a measured split over.
constexpr bool pays_little(uint32_t slots, uint32_t proportional) { return 3 * slots > 2 * proportional; }

struct SlotRequest {
    DepthNeeds needs;
    uint32_t vc = 0;
};

// Slots per request, in the same order; the first wins a tie. `budget` must hold the minimum for each.
std::vector<uint32_t> share_slots(const std::vector<SlotRequest>& requests, uint32_t budget);

// The first two rules alone.
std::vector<uint32_t> share_in_proportion(const std::vector<SlotRequest>& requests, uint32_t budget);

}  // namespace tt::tt_fabric::graph
