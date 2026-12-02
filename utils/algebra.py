import torch
import itertools

def tensorPower(A: torch.Tensor,
                n: int) -> torch.Tensor:
    """Compute the n-fold tensor (Kronecker) power of A,
       i.e. torch.kron applied to n copies of A.
    import itertools

    Args:
        A:      Tensor of any shape [dim_0, dim_1, ...]. For a stack of matrices
                [k, d, d], the result stacks every n-fold product of them.
        n:      Number of factors (at least 1).

    Returns:
        A_n:    Tensor of shape [dim_0**n, dim_1**n, ...].
    """
    if n == 1:
        return A
    return torch.kron(tensorPower(A, n-1), A)

def applyChannel_toPure(psi_RA : torch.Tensor,
                        K      : torch.Tensor,
                        n      : int ) -> torch.Tensor:
    """
        applies n-tensor powers of the channel defined by Kraus operators K to
         the bi-partide state psi_RA on R^otimes n and A^otimes n.
         Computed channel output is then given as density matrix.

        Arguements:
            psi_RA : torch.Tensor of shape [dR ** m, dA ** n]
                        The input bipartite tensor power states 
                        on R^otimes m and A^otimes n.
            K      : torch.Tensor of shape [r, dB, dA]
                        The Kraus operators on a single A->B.
            n      : int
                        The qudit count on the A system, where channel is applied.

        Returns    : torch.Tensor [dR ** m, dR ** m, dB ** n, dB ** n]
                        The channel output of (id_R otimes N^{otimes n})(rho_RA),
                        where rho_RA = |psi_RA><psi_RA|.
    """

    joint_kraus = tensorPower(K, n)     # [r ** n, dB ** n, dA ** n]

    # 1. Apply each joint Kraus operator to the A index of psi_RA.
    branches = torch.einsum("kba,ra->krb", joint_kraus, psi_RA)  # [r ** n, dR ** m, dB ** n]

    # 2. Sum the outer products of the branches over the Kraus index k.
    rho_RB = torch.einsum("krb,ksc->rsbc", branches, branches.conj()) # [dR ** m, dR ** m, dB ** n, dB ** n]
    return rho_RB


def partialTrace(rho_RA : torch.Tensor) -> torch.Tensor:
    """
        traces out the first system of the given density matrix.
         The bipartide density matrix is treated as [dR, dR, dA, dA],
         and traces the first system.
        
        Arguement:
            rho_RA : torch.Tensor of shape [dR, dR, dA, dA]
        
        Returns    : torch.Tensor [dA, dA]
    """
    # The repeated index r sets R row = R col and sums over it: the trace over R.
    return torch.einsum("rrab->ab", rho_RA)


def mergeTensor(rho_RA : torch.Tensor) -> torch.Tensor:
    """
        merges bipartide density matrix of shape [dR, dR, dA, dA]
         to a single density matrix of shape [dR * dA, dR * dA]
        
        Arguement:
            rho_RA : torch.Tensor of shape [dR, dR, dA, dA]
        
        Returns    : torch.Tensor of shape [dR * dA, dR * dA]
    """
    dR = rho_RA.shape[0]
    dA = rho_RA.shape[2]

    rho_RA = torch.permute(rho_RA, (0,2,1,3))  # [dR, dA, dR, dA] 
    rho_RA = rho_RA.reshape(dR*dA, dR*dA)      # [dR * dA, dR * dA]

    return rho_RA



def inputLabels(m   : int,
                n   : int, 
                dR  : int = 2,
                dA  : int = 2,
                encoding : str = "d-ary") -> torch.Tensor:
    """
        computes the full input label encoding for each standard basis of the
         bipartide R^m A^n space. At [i, j, :] holds the floating point encoding
         of \i>_R\j>_A standard basis.
        Three options are available:
            "d-ary"     = yields n+m length encoding of uniformly spaced fractions/
            "bitstring" = each qudit d gets mapped to binary bit string.
                          encoding length of m log dR + n log dA
            "one-hot"   = one-hot encoding for each qudit d
                          encoding length of m * dR + n * dA

        Arguements:
            m           : int
                 Reference qudit count.
            n           : int
                 Input qudit count.
            dR          : int   = 2
                 Reference qudit size. Qubit by default.
            dA          : int   = 2
                 Input qudit size. Qubit by default.
            encoding    : str "d-ary" | "bitstring" | "one-hot" 
                 encoding type.
        
        Returns : torch.Tensor [dR ** m, dA ** n, n + m]
                 The qudit string corresponding to each R^otimes n A^otimes n basis.
                 The index [i, j, :] holds qudit-string for \i>_R\j>_A standard basis.
    """
    if encoding == "d-ary":
        A_options = torch.linspace(0, 1, dA).tolist()
        R_options = torch.linspace(0, 1, dR).tolist()

    elif encoding == "bitstring":
        A_bitlength = int(torch.tensor(dA).log2().ceil())
        R_bitlength = int(torch.tensor(dR).log2().ceil())
        A_options = [f'{i:0{A_bitlength}b}' for i in range(dA)]
        R_options = [f'{i:0{R_bitlength}b}' for i in range(dR)]

    elif encoding == "one-hot":
        # Generate One-Hot encoding by using identity matrix
        A_options = torch.eye(dA, dA, dtype=torch.int).tolist()
        A_options = [[str(b) for b in a] for a in A_options]
        A_options = ["".join(a) for a in A_options]
        R_options = torch.eye(dR, dR, dtype=torch.int).tolist()
        R_options = [[str(b) for b in a] for a in R_options]
        R_options = ["".join(a) for a in R_options]

    dA_labels = itertools.product(A_options, repeat = n)
    dR_labels = itertools.product(R_options, repeat = m)
    dRdA_labels = (itertools.product(dR_labels, [list(dA_labels)]))
    # currently, is list of (R_labels, every A_label list)
    # The next line adds each R_label to A_labels to form 3d list ready for torch tensor
    dRdA_labels = [[ list(prex + sec) for sec in sec_list] for (prex, sec_list) in dRdA_labels]

    # Above works even for using strings for bitstring and one-hot encodings
    # Need just to merge back to int list
    if encoding == "bitstring" or encoding == "one-hot":
        # For the other options, currenrly holds list of bit-string
        # need to merge them all to single list of 0 or 1
        dRdA_labels = [ [ list("".join(col)) for col in row] for row in dRdA_labels]
        dRdA_labels = [[[int(a) for a in b] for b in c] for c in dRdA_labels]

    return torch.tensor(dRdA_labels, dtype = torch.float64)


def schmidt_codewords(psi_RA: torch.Tensor, atol: float | None = None
                      ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract the system codewords and their probabilities from a trained state.

    Args:
        psi_RA: torch.Tensor [2**m, 2**n] for m reference qubits
            and n system qubits. psi_RA[r, a] is the amplitude of |r⟩_R |a⟩_A.
        atol: Optional cutoff for keeping a Schmidt amplitude. By default,
            amplitudes at numerical precision are treated as zero.

    Returns:
        k is the number of codewords kept.
        probabilities: torch.Tensor [k], largest first. probabilities[j] is the weight
            of codeword j in the system input state before the channel acts.
        ref_basis: torch.Tensor [2**m, k]. ref_basis[:, i] is the reference
            state paired with codeword i.
        words_A: torch.Tensor [k, 2**n]. words_A[i] is codeword i in the
            computational basis.
    """
    if psi_RA.ndim != 2 or not psi_RA.is_complex():
        raise ValueError("Expected a complex amplitude matrix [2**m, 2**n].")
    norm = torch.linalg.vector_norm(psi_RA)
    if not torch.isclose(norm, torch.ones_like(norm), rtol=1e-6, atol=1e-12):
        raise ValueError("Expected a normalized input state.")
    ref_basis, singular_values, words_A = torch.linalg.svd(psi_RA.detach(), full_matrices=False)
    if atol is None:
        atol = singular_values[0] * max(psi_RA.shape) * torch.finfo(singular_values.dtype).eps
    elif atol < 0:
        raise ValueError("atol must be nonnegative.")
    keep = singular_values > atol
    # PyTorch returns Vh. Its rows already contain the system ket coefficients.
    return singular_values[keep].square(), ref_basis[:, keep], words_A[keep]


def show_codewords(
    psi_RA: torch.Tensor,
    min_probability: float = 1e-6,
    min_amplitude: float = 0.01,

    perc=6
) -> list[str]:

    """Display the codewords of a trained state.

    Args:
        psi_RA: Normalized complex state [2**m, 2**n].
        min_probability: Show codewords with at least this Schmidt probability.
        min_amplitude: Show basis strings with amplitude magnitude at least this large.
    Returns:
        One LaTeX string per displayed codeword.
    """

    from IPython.display import Math, display

    probabilities, _, words_A = schmidt_codewords(psi_RA)
    n = words_A.shape[1].bit_length() - 1
    latex_words = []

    for j, p in enumerate(probabilities.tolist()):
        if p < min_probability:
            continue

        # Choose a global phase that makes the largest amplitude real and positive.
        word = words_A[j]
        largest = word[word.abs().argmax()]
        word = word * (largest.conj() / largest.abs())

        terms = []
        for index, amplitude in enumerate(word.tolist()):
            if abs(amplitude) < min_amplitude or amplitude == 0:
                continue

            bits = format(index, f"0{n}b")  # For three qubits, index 3 gives "011".
            real, imag = round(amplitude.real, 3), round(amplitude.imag, 3)

            if imag != 0:
                coefficient = rf"\left({real:g}{imag:+g}i\right)"
            elif real == 1:
                coefficient = ""
            elif real == -1:
                coefficient = "-"
            else:
                coefficient = f"{real:g}"

            terms.append(rf"{coefficient}\lvert {bits}\rangle")

        expression = " + ".join(terms).replace("+ -", "- ")
        if not expression:
            expression = r"\text{all amplitudes below display cutoff}"

        latex = rf"\lvert c_{{{j}}}\rangle \approx {expression}"
        print(f"Codeword {j} has Schmidt probability {p:.6f} ({p:.2%}).")
        display(Math(latex))
        latex_words.append(latex)


    return latex_words
