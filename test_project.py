import json
import unittest
import numpy as np
from model import ROOT, FEATURES, auc, read_data, fit, predict, compare, top_k

class TestProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train,cls.test=read_data()
        cls.model=fit(cls.train)
        cls.scores=predict(cls.model,cls.test[FEATURES])

    def test_artifacts(self):
        saved=json.loads((ROOT/"results/model.json").read_text())
        self.assertEqual(self.model["features"],FEATURES)
        self.assertTrue(np.allclose(saved["coef"],self.model["coef"],atol=1e-8))
        r=compare(self.test,self.scores)
        self.assertEqual((len(self.train),len(self.test)),(6498,6064))
        self.assertEqual((r["model"]["tp"],r["model"]["fp"],r["model"]["fn"],r["model"]["tn"]),(932,636,1251,3245))
        self.assertAlmostEqual(r["auc"],.70774134,places=7)
        self.assertEqual((r["rule"]["tp"],r["same_limit"]["tp"]),(368,367))

    def test_auc_and_capacity(self):
        self.assertAlmostEqual(auc([0,1],[.5,.5]),.5)
        self.assertAlmostEqual(auc([0,1],[0.,1.]),1.)
        for k in (0,1,392,6064):
            self.assertEqual(top_k(self.scores,k).sum(),k)

    def test_ranges(self):
        for x in [[-1]*7,[0]*6+[2],[0]*5,[0]*5+[8,1],[1.5]*7,[np.nan]*7]:
            with self.assertRaises(ValueError):
                predict(self.model,x)
        for x in [[0]*7,[7]*6+[1]]:
            self.assertTrue(0<predict(self.model,x)<1)

    def test_streamlit(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertIn("52,6 %"," ".join(e.value for e in app.markdown))
        app.toggle[0].set_value(False).run()
        self.assertIn("92,0 %"," ".join(e.value for e in app.markdown))
        app.slider[0].set_value(1000).run()
        self.assertEqual(app.metric[1].value,"697")
        app.slider[1].set_value(40).run()
        self.assertEqual(app.metric[4].value,"65,6 %")
        self.assertFalse(app.exception)
if __name__=="__main__":
    unittest.main(verbosity=2)
