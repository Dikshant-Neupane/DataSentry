import pandas as pd
import pytest
from datasentry import DataProfiler

def validity(name):
    df = pd.DataFrame({name: [-5, -3, -1, 2]})
    return DataProfiler(df).calculate_quality_score()["pillars"]["validity"]

@pytest.mark.parametrize("name", ["average", "average_temperature", "percentage_change"])
def test_negatives_allowed(name):
    assert validity(name) == 100

@pytest.mark.parametrize("name", ["age", "customer_age", "customerAge", "Age",
                                  "price", "unit_price", "salary", "baseSalary"])
def test_negatives_penalised(name):
    assert validity(name) < 100
