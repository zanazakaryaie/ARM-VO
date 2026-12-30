#pragma once

#include "Types.hpp"

#include <stdexcept>

namespace armvo
{

inline void validateLoopClosure(const ArmVoConfig& config)
{
    if (!ARMVO_ENABLE_LOOP_CLOSURE && config.loopClosureEnabled)
    {
        throw std::invalid_argument(
            "Loop closure is not available in this build. Rebuild ARM-VO with -DENABLE_LOOP_CLOSURE=ON.");
    }
}

} // namespace armvo
