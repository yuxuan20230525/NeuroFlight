"""Keep research imports and existing SB3 class references compatible."""

from neuroflight.training.stable_reward_split_credit import (
    SPLIT_BONUS_CREDIT, UNDISCOUNTED_SPLIT_BONUS_CREDIT, BonusContext, BonusTransition,
    BonusValueEstimator, SplitBonusMonitor, SplitBonusPPO, bonus_advantages,
)
