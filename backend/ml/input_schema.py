import pandera as pa


def build_input_schema(specs: dict) -> pa.DataFrameSchema:
    columns = {}
    for name, spec in specs.items():
        checks = []
        dtype = spec.get("dtype")
        if dtype == "numeric":
            column_type = float
            if spec.get("min") is not None:
                checks.append(pa.Check.greater_than_or_equal_to(spec["min"]))
            if spec.get("max") is not None:
                checks.append(pa.Check.less_than_or_equal_to(spec["max"]))
        else:
            column_type = str
            if dtype == "category" and spec.get("allowed"):
                checks.append(pa.Check.isin([str(value) for value in spec["allowed"]]))

        # Prediction preprocessing handles omissions via the saved fill values.
        columns[name] = pa.Column(
            column_type, checks=checks, nullable=True, coerce=True, required=False
        )

    return pa.DataFrameSchema(columns)
