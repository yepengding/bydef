"""Format the LaTeX rows of Table V from paired comparison statistics."""

COLUMNS = (
    ("revision_r1_confirmatory", "clean"),
    ("revision_r1_confirmatory", "sign_reversal"),
    ("revision_r1_confirmatory", "antipodal_update_split"),
    ("revision_r1_confirmatory", "radius_saturating_collusion"),
    ("revision_r2_threshold_attacks", "echo"),
    ("revision_r2_threshold_attacks", "ipm"),
    ("revision_r2_threshold_attacks", "alie"),
)
ROWS = (
    ("Bydef-oracle", "Bydef-oracle"),
    ("NNA", "NNA"),
    ("CS+-RG", "\\csrg{}"),
    ("BRIDGE", "BRIDGE"),
    ("AdaptiveCG", "Adaptive CG"),
    ("BALANCE", "BALANCE"),
    ("NoisyGossip", "Noisy gossip"),
)


def _number(value: float, italic: bool) -> str:
    text = f"{value:.3f}"
    if text == "-0.000":
        text = "0.000"
    return f"\\mathit{{{text}}}" if italic else text


def _cell(contrast: dict | None) -> str:
    if contrast is None:
        return "--"
    mean = contrast["mean_difference"]
    low = contrast["ci95_low"]
    below = contrast["ci95_high"] < 0
    text = f"${_number(mean, below)}$\\,[${_number(low, below)}$]"
    if low > 0:
        return f"{{\\boldmath{text}}}"
    return text


def table_v(statistics: dict) -> str:
    lines = []
    contrasts = {c["contrast_id"]: c for c in statistics["descriptive_contrasts"]}
    absolute = {
        (a["block"], a["method"], a["condition"]): a
        for a in statistics["absolute"]
        if a["model"] == "dp_linear" and a["pool_size"] == 8
    }
    taa = [absolute[(block, "Bydef", condition)]["taa_mean"] for block, condition in COLUMNS]
    lines.append("Bydef TAA & " + " & ".join(f"{value:.3f}" for value in taa) + " \\\\")
    lines.append("\\midrule")
    for method, label in ROWS:
        cells = [
            _cell(contrasts.get(f"{block}:{method}:{condition}")) for block, condition in COLUMNS
        ]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
    bracket = {c["contrast_id"]: c for c in statistics["bracketing"]}
    for reference, label in (("LocalOnly", "Local training"), ("OracleGossip", "Oracle gossip")):
        cells = ["--"]
        for _, condition in COLUMNS[1:4]:
            cells.append(_cell(bracket.get(f"bracket:{reference}:{condition}")))
        cells += ["--", "--", "--"]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    return "\n".join(lines) + "\n"
