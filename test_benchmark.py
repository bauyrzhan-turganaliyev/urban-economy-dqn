"""Small deterministic smoke tests; run python -m unittest -v."""
import unittest
import numpy as np
from urban_economy_rl_benchmark import reset, step, state_key, heuristic
from urban_economy_dqn_benchmark import Network, features

class BenchmarkTests(unittest.TestCase):
    def test_seeded_environment(self):
        a,b = np.random.default_rng(42),np.random.default_rng(42)
        s,t = reset(a),reset(b)
        for action in (0,1,2,3)*9:
            s,r = step(s,action,a)
            t,q = step(t,action,b)
            self.assertEqual((s,r),(t,q))
            self.assertTrue(0.01 <= s[0] <= .29 and 0 <= s[1] <= 1 and 0 <= s[2] <= 1)
            self.assertIn(s[3],(-1,0,1))
            self.assertIn(heuristic(s), range(4))
            self.assertEqual(len(state_key(*s)), 4)
    def test_network_training_and_copy(self):
        rng=np.random.default_rng(42)
        online,target=Network(rng),Network(rng)
        x=features(reset(rng))[None,:]
        old=online.forward(x)[0].copy()
        self.assertEqual(old.shape,(1,4))
        for _ in range(50):
            online.fit(x,np.array([0]),np.array([2.0]))
        self.assertLess(abs(online.forward(x)[0][0,0]-2),abs(old[0,0]-2))
        target.copy_from(online)
        np.testing.assert_array_equal(target.forward(x)[0],online.forward(x)[0])
        online.fit(x,np.array([0]),np.array([2.0]))
        self.assertFalse(np.array_equal(target.p[-1],online.p[-1]))
if __name__ == "__main__":
    unittest.main()
