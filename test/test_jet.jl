using JET
using IndividualBasedPopulationDynamics
using Test

@testset "JET static analysis" begin
    JET.test_package(
        IndividualBasedPopulationDynamics;
        target_modules = (IndividualBasedPopulationDynamics,),
        toplevel_logger = nothing,
    )
end
