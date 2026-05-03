cmake_minimum_required(VERSION 3.20)

project(simple_trace LANGUAGES CXX)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)

Python3_add_library(simple_trace_eval_frame MODULE WITH_SOABI native/eval_frame.cpp)
target_compile_features(simple_trace_eval_frame PRIVATE cxx_std_17)
set_target_properties(simple_trace_eval_frame PROPERTIES OUTPUT_NAME "_eval_frame")

install(
  TARGETS simple_trace_eval_frame
  LIBRARY DESTINATION simple_trace/_native
  RUNTIME DESTINATION simple_trace/_native
)
