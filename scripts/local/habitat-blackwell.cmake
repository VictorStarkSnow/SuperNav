# The upstream rasterizer hardcodes pre-Blackwell SMs. Override after targets
# have been declared, without editing the Habitat-GS source checkout.
function(supernav_blackwell_targets)
  if(TARGET gaussian_rasterizer_kernels)
    target_include_directories(gaussian_rasterizer_kernels PRIVATE "$ENV{CUDA_HOME}/include")
    set_property(TARGET gaussian_rasterizer_kernels PROPERTY CUDA_ARCHITECTURES 120)
  endif()
  if(TARGET habitat_sim_bindings)
    set_property(TARGET habitat_sim_bindings PROPERTY INSTALL_RPATH "$ORIGIN;$ORIGIN/../../../..")
  endif()
endfunction()
cmake_language(DEFER CALL supernav_blackwell_targets)
