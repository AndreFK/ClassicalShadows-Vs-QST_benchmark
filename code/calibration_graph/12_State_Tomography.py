# %% {Imports}
from qualibrate import QualibrationNode, NodeParameters
from quam_libs.components import QuAM, Transmon
from quam_libs.macros import qua_declaration, active_reset, readout_state
from qualang_tools.multi_user import qm_session
from qualang_tools.units import unit
from qualang_tools.results import fetching_tool
from qm.qua import *
from qm import SimulationConfig

from typing import Literal, Optional, List
import numpy as np
import matplotlib.pyplot as plt
import time

# %% {Node_parameters}
class TomographyParameters(NodeParameters):
    qubits: Optional[List[str]] = ["q4"]
    use_state_discrimination: bool = True
    num_shots_per_basis: int = 1000   # shots per {X,Y,Z}
    flux_point_joint_or_independent: Literal["joint", "independent"] = "independent"
    reset_type_thermal_or_active: Literal["thermal", "active"] = "active"
    simulate: bool = False
    simulation_duration_ns: int = 2500
    timeout: int = 100
    load_data_id: Optional[int] = None

description = """Quantum State Tomography:
Measures <sigma_x>, <sigma_y>, <sigma_z> by repeatedly preparing the state and
measuring in the X, Y, Z bases. Reconstructs the Bloch vector and
density matrix for comparison with classical shadows.
"""

node = QualibrationNode(name="12_Quantum_State_Tomography",description=description,parameters=TomographyParameters())

# %% {Initialize_QuAM_and_QOP}
u = unit(coerce_to_integer=True)

machine = QuAM.load()
config = machine.generate_config()

if node.parameters.load_data_id is None:
    qmm = machine.connect()

if node.parameters.qubits is None or node.parameters.qubits == "":
    qubits = machine.active_qubits
else:
    qubits = [machine.qubits[q] for q in node.parameters.qubits]

num_qubits = len(qubits)

n_shots = node.parameters.num_shots_per_basis
flux_point = node.parameters.flux_point_joint_or_independent
reset_type = node.parameters.reset_type_thermal_or_active

# %% {Utility functions}
def apply_pauli_basis_rotation(qubit: Transmon, pauli_id: int):
    """
    Apply the basis rotation to measure in the specified Pauli basis.
    pauli_id: 0=X, 1=Y, 2=Z.
    """
    with switch_(pauli_id, unsafe=True):
        with case_(0):  # X measurement
            qubit.xy.play("y90")
        with case_(1):  # Y measurement
            qubit.xy.play("-x90")
        with case_(2):  # Z measurement
            pass


def apply_circuit_template(qubit: Transmon):
    """
    User-specified state-preparation circuit.
    Example: prepare |+> with a Y90 pulse.
    """
    qubit.xy.play("y90")

# %% {QUA_program}
with program() as tomography_prog:
    shot = declare(int)
    pauli_id = declare(int) 

    I, I_st, Q, Q_st, n, n_st = qua_declaration(num_qubits=num_qubits)
    state_x = [declare(int) for _ in range(num_qubits)]
    state_y = [declare(int) for _ in range(num_qubits)]
    state_z = [declare(int) for _ in range(num_qubits)]

    state_x_st = [declare_stream() for _ in range(num_qubits)]
    state_y_st = [declare_stream() for _ in range(num_qubits)]
    state_z_st = [declare_stream() for _ in range(num_qubits)]

    # Bring qubits to desired flux point once
    for i, qubit in enumerate(qubits):
        align()
        machine.set_all_fluxes(flux_point=flux_point, target=qubit)

    # --- Measure in X basis ---
    with for_(shot, 0, shot < n_shots, shot + 1):

        for qubit in qubits:
            if reset_type == "active":
                active_reset(qubit, "readout")
            else:
                qubit.resonator.wait(qubit.thermalization_time * u.ns)

        align()

        for qubit in qubits:
            apply_circuit_template(qubit)

        align()

        # Set pauli_id = 0 (X) and call helper
        assign(pauli_id, 0)
        for i, qubit in enumerate(qubits):
            apply_pauli_basis_rotation(qubit, pauli_id)

        align()

        for i, qubit in enumerate(qubits):
            readout_state(qubit, state_x[i])
            save(state_x[i], state_x_st[i])

    # --- Measure in Y basis ---
    with for_(shot, 0, shot < n_shots, shot + 1):

        for qubit in qubits:
            if reset_type == "active":
                active_reset(qubit, "readout")
            else:
                qubit.resonator.wait(qubit.thermalization_time * u.ns)

        align()

        for qubit in qubits:
            apply_circuit_template(qubit)

        align()

        # pauli_id = 1 (Y)
        assign(pauli_id, 1)
        for i, qubit in enumerate(qubits):
            apply_pauli_basis_rotation(qubit, pauli_id)

        align()

        for i, qubit in enumerate(qubits):
            readout_state(qubit, state_y[i])
            save(state_y[i], state_y_st[i])

    # --- Measure in Z basis ---
    with for_(shot, 0, shot < n_shots, shot + 1):

        for qubit in qubits:
            if reset_type == "active":
                active_reset(qubit, "readout")
            else:
                qubit.resonator.wait(qubit.thermalization_time * u.ns)

        align()

        for qubit in qubits:
            apply_circuit_template(qubit)

        align()

        # pauli_id = 2 (Z)
        assign(pauli_id, 2)
        for i, qubit in enumerate(qubits):
            apply_pauli_basis_rotation(qubit, pauli_id)

        align()

        for i, qubit in enumerate(qubits):
            readout_state(qubit, state_z[i])
            save(state_z[i], state_z_st[i])

    with stream_processing():
        for i in range(num_qubits):
            state_x_st[i].buffer(n_shots).map(FUNCTIONS.average()).save(f"mean_x_q{i}")
            state_y_st[i].buffer(n_shots).map(FUNCTIONS.average()).save(f"mean_y_q{i}")
            state_z_st[i].buffer(n_shots).map(FUNCTIONS.average()).save(f"mean_z_q{i}")

# %% {Simulate_or_execute}
if node.parameters.simulate:
    simulation_config = SimulationConfig(duration=node.parameters.simulation_duration_ns)
    job = qmm.simulate(config, tomography_prog, simulation_config)
    samples = job.get_simulated_samples()
    fig, ax = plt.subplots(nrows=len(samples.keys()), sharex=True)
    for i, con in enumerate(samples.keys()):
        plt.subplot(len(samples.keys()), 1, i + 1)
        samples[con].plot()
        plt.title(con)
    plt.tight_layout()
    node.results["figure"] = plt.gcf()
    node.machine = machine
    node.save()

elif node.parameters.load_data_id is None:
    node.results = {}
    with qm_session(qmm, config, timeout=node.parameters.timeout) as qm:
        # Record start time
        start_time = time.time()
        job = qm.execute(tomography_prog)
        # Wait for job to complete by waiting for results (blocks until ready)
        if num_qubits > 0:
            job.result_handles.get(f"mean_x_q0").wait_for_values(1)
        # Record end time
        end_time = time.time()
        execution_time = end_time - start_time
        node.results["execution_time_seconds"] = execution_time
        print(f"QST job completed in {execution_time:.2f} seconds ({execution_time/60:.2f} minutes)")
else:
    node = node.load_from_id(node.parameters.load_data_id)
    job = None  # data will come from node.results

# %% {Data_fetching_and_analysis}
import numpy.linalg as la

if node.parameters.load_data_id is None:
    handles = job.result_handles
    bloch_vectors = {}
    density_matrices = {}

    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    Id = np.eye(2, dtype=complex)

    for i, qubit in enumerate(qubits):
        mx = handles.get(f"mean_x_q{i}").fetch_all()
        my = handles.get(f"mean_y_q{i}").fetch_all()
        mz = handles.get(f"mean_z_q{i}").fetch_all()

        mx = 2 * mx - 1
        my = 2 * my - 1
        mz = 2 * mz - 1

        r = np.array([mx, my, mz], dtype=float)
        bloch_vectors[qubit.name] = r

        rho = 0.5 * (Id + r[0]*sx + r[1]*sy + r[2]*sz)
        density_matrices[qubit.name] = rho
    
    bloch_vectors_dict = {}
    for qubit_name, r in bloch_vectors.items():
        bloch_vectors_dict[qubit_name] = {"X": float(r[0]), "Y": float(r[1]), "Z": float(r[2])}
    
    # Convert complex numbers to JSON-serializable format: [real, imag] for each element
    density_matrices_list = {}
    for qubit_name, rho in density_matrices.items():
        rho_list = []
        for row in rho:
            rho_list.append([[float(z.real), float(z.imag)] for z in row])
        density_matrices_list[qubit_name] = rho_list

    node.results["bloch_vectors"] = bloch_vectors
    node.results["bloch_vectors_tomography"] = bloch_vectors_dict  
    node.results["density_matrices"] = density_matrices  
    node.results["density_matrices_tomography"] = density_matrices_list  
    
    # Compute fidelities with |+> state: F = (1 + rX)/2
    fidelities_tomography = {}
    for qubit in qubits:
        rX = float(bloch_vectors_dict[qubit.name]["X"])
        # For |+> = (|0> + |1>)/sqrt(2), F = (1 + rX)/2
        fidelities_tomography[qubit.name] = 0.5 * (1.0 + rX)
    
    node.results["fidelities_tomography"] = fidelities_tomography
    
    # Count basis usage for each qubit 
    n_shots = node.parameters.num_shots_per_basis
    basis_counts = {}
    for qubit in qubits:
        basis_counts[qubit.name] = {
            'X': n_shots,
            'Y': n_shots,
            'Z': n_shots
        }
    
    print(f"Quantum State Tomography completed:")
    print(f"  Number of qubits: {num_qubits}")
    print(f"  Shots per basis: {n_shots}")
    print(f"  Total shots per qubit: {n_shots * 3}")
    print(f"\nBasis counts per qubit:")
    for qubit_name, counts in basis_counts.items():
        print(f"  {qubit_name}: X={counts['X']}, Y={counts['Y']}, Z={counts['Z']}")
    
    print(f"\nBloch vectors from tomography:")
    for qubit_name, bloch in bloch_vectors_dict.items():
        print(f"  {qubit_name}: X={bloch['X']:.4f}, Y={bloch['Y']:.4f}, Z={bloch['Z']:.4f}")
    
    print(f"\nFidelities with |+> state (from tomography):")
    for qubit_name, fidelity in fidelities_tomography.items():
        print(f"  {qubit_name}: F = {fidelity:.4f}")

    node.results["basis_counts"] = basis_counts

    fig, axes = plt.subplots(1, num_qubits, figsize=(5 * num_qubits, 4))
    if num_qubits == 1:
        axes = [axes]

    for ax, qubit in zip(axes, qubits):
        r = bloch_vectors[qubit.name]
        ax.bar(["X", "Y", "Z"], r, alpha=0.7)
        ax.set_ylim(-1.1, 1.1)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_title(f"{qubit.name} - QST")
        ax.set_ylabel("Average outcome")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
    node.results["figure"] = plt.gcf()

    node.outcomes = {q.name: "successful" for q in qubits}
    node.results["initial_parameters"] = node.parameters.model_dump()
    node.machine = machine
    node.save()
