import numpy as np


def clinical_matrix(rows):
    columns = ("Age", "Height", "Weight", "Waist", "Hipline", "SBP", "DBP")
    matrix = np.array([[float(r[c]) for c in columns] for r in rows])
    if not np.isfinite(matrix).all() or np.any(matrix[:, 1] <= 0):
        raise ValueError("Invalid measurements in release")
    bmi = matrix[:, 2] / (matrix[:, 1] / 100) ** 2
    sex = [{"_1": 0, "_2": 1}[r["Gender"]] for r in rows]
    return np.column_stack([matrix, sex, bmi])
