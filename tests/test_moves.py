import numpy as np

from zeus.moves import GaussianMove, RandomMove


def test_random_move_directions_are_unit_vectors():
    np.random.seed(0)
    # 2 * mu0 = 1, so every walker's direction should have unit norm.
    directions, _ = RandomMove(tune=False, mu0=0.5).get_direction(
        np.zeros((10, 3)), mu=1.0
    )
    assert directions.shape == (10, 3)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1.0)


def test_gaussian_move_one_dimension():
    np.random.seed(0)
    directions, _ = GaussianMove().get_direction(np.random.randn(10, 1), mu=1.0)
    assert directions.shape == (10, 1)
    assert np.all(np.isfinite(directions))
