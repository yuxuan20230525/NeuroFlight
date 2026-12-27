# SITL replay only. No actuator topics or flight-mode registration.
if(NOT PX4_PLATFORM STREQUAL "posix")
  message(FATAL_ERROR "NeuroFlight replay requires POSIX SITL")
endif()
px4_add_module(
  MODULE examples__neuroflight
  MAIN neuroflight
  SRCS replay.cpp ../../cpp/neuroflight_actor.cpp
  INCLUDES ../../cpp
)
