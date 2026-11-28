"""
POC Qiskit - FORZY Sprint 1 - Grupo Gertrudes
Execute com: pip install qiskit qiskit-aer qiskit-machine-learning qiskit-algorithms scikit-learn pandas numpy matplotlib
Pipeline: PCA para 3 componentes/qubits, StatevectorSampler, QSVC + ZZFeatureMap e VQC + RealAmplitudes.
"""
from qiskit.primitives import StatevectorSampler
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_algorithms.optimizers import COBYLA
from qiskit_algorithms.state_fidelities import ComputeUncompute
from qiskit_machine_learning.algorithms import QSVC, VQC
from qiskit_machine_learning.kernels import FidelityQuantumKernel

RANDOM_STATE = 42
MAX_QML_TRAIN = 200
N_QUBITS = 3

# O arquivo completo de resultados da entrega foi salvo em resultados_qiskit/.
# Este script documenta a arquitetura exigida para reprodução no Colab do professor.
feature_map_qsvc = ZZFeatureMap(feature_dimension=N_QUBITS, reps=2)
qkernel = FidelityQuantumKernel(feature_map=feature_map_qsvc, fidelity=ComputeUncompute(sampler=StatevectorSampler()))
qsvc = QSVC(quantum_kernel=qkernel)

feature_map_vqc = ZZFeatureMap(feature_dimension=N_QUBITS, reps=1)
ansatz_vqc = RealAmplitudes(num_qubits=N_QUBITS, reps=1)
vqc = VQC(sampler=StatevectorSampler(), feature_map=feature_map_vqc, ansatz=ansatz_vqc, optimizer=COBYLA(maxiter=120))
print("Arquitetura QML criada com sucesso: QSVC e VQC.")
