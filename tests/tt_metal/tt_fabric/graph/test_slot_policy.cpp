// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The allocation policy by itself (graph/slot_policy.hpp), on made-up needs: no router, role, ring or packet size.

#include <gtest/gtest.h>

#include <vector>

#include "tt_metal/fabric/graph/slot_policy.hpp"

namespace tt::tt_fabric::graph {
namespace {

using Slots = std::vector<uint32_t>;

SlotRequest wants(uint32_t full_rate) { return {.needs = {.full_rate = full_rate}}; }

TEST(FabricSlotPolicy, SharesInProportionShortOrNot) {
    const std::vector<SlotRequest> requests = {wants(20), wants(10), wants(10)};
    EXPECT_EQ(share_slots(requests, 20), (Slots{10, 5, 5}));
    EXPECT_EQ(share_slots(requests, 40), (Slots{20, 10, 10}));
    EXPECT_EQ(share_slots(requests, 80), (Slots{40, 20, 20}));
    EXPECT_EQ(share_slots(requests, 6), (Slots{2, 2, 2}));
    EXPECT_ANY_THROW(share_slots(requests, 5));
    EXPECT_TRUE(share_slots({}, 5).empty());
}

TEST(FabricSlotPolicy, NoneGetsMoreThanItsMost) {
    auto capped = wants(10);
    capped.needs.most = 12;
    EXPECT_EQ(share_slots({capped, wants(10)}, 40), (Slots{12, 28}));
    EXPECT_EQ(share_slots({capped, capped}, 40), (Slots{12, 12}));  // the rest stays unused
}

TEST(FabricSlotPolicy, FloorsComeFirstAndRiseTogether) {
    auto floored = wants(7);
    floored.needs.floor = 8;
    EXPECT_EQ(share_slots({floored, wants(20)}, 16), (Slots{8, 8}));
    EXPECT_EQ(share_slots({floored, floored, wants(20)}, 13), (Slots{6, 5, 2}));
}

TEST(FabricSlotPolicy, FillsWhatLimitsAVcOnlyWhileTheOthersTolerateIt) {
    auto limiting = wants(16);
    limiting.needs.limits_its_vc = true;
    auto other = wants(16);
    other.needs.tolerable = 12;
    EXPECT_EQ(share_slots({limiting, other}, 28), (Slots{16, 12}));
    EXPECT_EQ(share_slots({limiting, other}, 27), (Slots{14, 13}));
}

// What another VC's channel tolerates is not asked, but it keeps over two thirds of its proportional share.
TEST(FabricSlotPolicy, FillsWhatLimitsAVcOnlyWhileOtherVcsPayLittle) {
    auto limiting = wants(16);
    limiting.needs.limits_its_vc = true;
    auto other = wants(8);
    other.vc = 1;
    EXPECT_EQ(share_in_proportion({limiting, other}, 21), (Slots{14, 7}));
    EXPECT_EQ(share_slots({limiting, other}, 21), (Slots{16, 5}));
    EXPECT_EQ(share_in_proportion({limiting, other}, 18), (Slots{12, 6}));
    EXPECT_EQ(share_slots({limiting, other}, 18), (Slots{12, 6}));  // not 16 and 2
    // each channel's loss counts, not their sum
    EXPECT_EQ(share_in_proportion({limiting, other, other, other}, 35), (Slots{14, 7, 7, 7}));
    EXPECT_EQ(share_slots({limiting, other, other, other}, 35), (Slots{16, 7, 6, 6}));

    EXPECT_TRUE(pays_little(5, 7));
    EXPECT_FALSE(pays_little(4, 6));
    EXPECT_FALSE(pays_little(3, 5));
}

// Shared in proportion the others would pass what they tolerate and leave it short: they start from there instead.
TEST(FabricSlotPolicy, TheOthersGiveUpToWhatTheyTolerate) {
    auto limiting = wants(16);
    limiting.needs.limits_its_vc = true;
    auto worker = wants(18);
    worker.needs.tolerable = 12;
    auto forward = wants(16);
    forward.needs.tolerable = 9;
    const std::vector<SlotRequest> requests = {worker, forward, forward, forward, limiting};
    EXPECT_EQ(share_slots(requests, 55), (Slots{12, 9, 9, 9, 16}));
    EXPECT_EQ(share_slots(requests, 54), share_in_proportion(requests, 54));
}

TEST(FabricSlotPolicy, WhatIsNotShortTakesNothingFromTheOthers) {
    auto limiting = wants(8);
    limiting.needs.limits_its_vc = true;
    limiting.needs.floor = 8;
    auto other = wants(16);
    other.needs.tolerable = 12;
    auto elsewhere = wants(16);
    elsewhere.vc = 1;
    const std::vector<SlotRequest> requests = {limiting, other, elsewhere};
    EXPECT_EQ(share_slots(requests, 28), share_in_proportion(requests, 28));
}

// The needs state no preference: on the same ones, each rule makes its own choice.
TEST(FabricSlotPolicy, ThePreferenceIsThePolicysNotTheNeeds) {
    auto limiting = wants(16);
    limiting.needs.limits_its_vc = true;
    auto other = wants(16);
    other.needs.tolerable = 12;
    const std::vector<SlotRequest> requests = {limiting, other, other, other};
    EXPECT_EQ(share_in_proportion(requests, 56), (Slots{14, 14, 14, 14}));
    EXPECT_EQ(share_slots(requests, 56), (Slots{16, 14, 13, 13}));
    // with enough for all, or too little for the others, they agree
    EXPECT_EQ(share_slots(requests, 64), share_in_proportion(requests, 64));
    EXPECT_EQ(share_slots(requests, 48), share_in_proportion(requests, 48));
}

}  // namespace
}  // namespace tt::tt_fabric::graph
