import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from quantforecast.data import read_prices, fit_scaler, windows, split_indices, synthetic_prices
from quantforecast.models import NumpyLSTM, RidgeAR, recursive_path
from quantforecast.evaluation import rolling_forecasts, metrics


class TestData(unittest.TestCase):
    def test_train_only_scaling(self):
        p = np.array([1.,2.,4.,100.])
        scaler = fit_scaler(p, 3)
        self.assertAlmostEqual(scaler.data_max_[0], np.log(4))
        self.assertGreater(scaler.transform([[np.log(100)]])[0,0],1)

    def test_windows_are_causal(self):
        x,y,t = windows(np.arange(12.),3,5,12)
        np.testing.assert_array_equal(x[0,:,0],[2,3,4])
        np.testing.assert_array_equal(y.ravel(),t)
        np.testing.assert_array_equal(x[:,-1,0],t-1)
        self.assertEqual(t[-1],11)

    def test_split(self):
        a,b=split_indices(800,10,60)
        self.assertEqual((a,b),(560,680))
        with self.assertRaises(ValueError):
            split_indices(80,10,60)

    def test_csv_validation(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"x.csv"
            f.write_text("Date,Close\n2024-01-02,2\n2024-01-01,1\n")
            np.testing.assert_equal(read_prices(f).values,[1,2])
            for invalid in [
                "Date,Close\n2024-01-01,1\n2024-01-03,2\n",
                "Date,Close\n2024-01-01,1\n2024-01-01,2\n",
                "Date,Close\n2024-01-01,0\n",
                "Date,Close\n2024-01-01,NaN\n",
            ]:
                f.write_text(invalid)
                with self.assertRaises(ValueError):
                    read_prices(f)


class TestLSTM(unittest.TestCase):
    def test_bptt_finite_differences(self):
        r=np.random.default_rng(7)
        x=r.normal(size=(3,4,1))
        y=r.normal(size=(3,1))
        model=NumpyLSTM(units=2,seed=7)
        _, gradients=model.loss_grad(x,y)
        eps=1e-5
        for key, param in model.p.items():
            numerical=np.zeros_like(param)
            for idx in np.ndindex(param.shape):
                v=param[idx]
                param[idx]=v+eps
                a=np.mean((model.predict(x)-y)**2)
                param[idx]=v-eps
                b=np.mean((model.predict(x)-y)**2)
                param[idx]=v
                numerical[idx]=(a-b)/(2*eps)
            np.testing.assert_allclose(gradients[key],numerical,rtol=2e-4,atol=1e-7)

    def test_learning_and_restore(self):
        x=np.ones((25,3,1))*.4
        y=np.ones((25,1))*.6
        model=NumpyLSTM(units=4,seed=3)
        before=np.mean((model.predict(x)-y)**2)
        hist=model.fit(x,y,x,y,epochs=40,batch_size=5,patience=10)
        after=np.mean((model.predict(x)-y)**2)
        self.assertLess(after,before)
        self.assertAlmostEqual(after,min(r["validation_mse_scaled"] for r in hist),places=7)

    def test_recursive_scaling(self):
        class Last:
            def predict(self,x):
                return x[:,-1,:]
        p=np.array([2.,5.,8.,12.])
        path=recursive_path(Last(),p,3,7,fit_scaler(p,3))
        np.testing.assert_allclose(path,np.repeat(12.,7))

    def test_alignment_and_no_future_context(self):
        s=synthetic_prices(200)
        values=s.values
        scaler=fit_scaler(values,120)
        z=scaler.transform(np.log(values).reshape(-1,1)).ravel()
        x,y,_=windows(z,10,0,120)
        model=RidgeAR().fit(x,y)
        a=rolling_forecasts(s,150,[1,7],10,scaler,{"RidgeAR":model},stride=5)
        edited=s.copy()
        edited.iloc[150:]*=10
        b=rolling_forecasts(edited,150,[1,7],10,scaler,{"RidgeAR":model},stride=5)
        first=a.origin_date.min()
        np.testing.assert_allclose(a[a.origin_date==first].prediction,b[b.origin_date==first].prediction)
        self.assertTrue((a.target_date-a.origin_date==pd.to_timedelta(a.horizon,unit="D")).all())
        self.assertTrue((a.target_date>=s.index[150]).all())
        self.assertEqual(a.groupby(["model","horizon"]).size().nunique(),1)

    def test_known_metrics(self):
        f=pd.DataFrame({"model":["RandomWalk","RandomWalk","LSTM","LSTM"],
                        "horizon":[1]*4,"origin_close":[10]*4,
                        "actual":[12,8,12,8],"prediction":[10,10,11,9]})
        m=metrics(f).set_index("model")
        self.assertAlmostEqual(m.loc["LSTM","RMSE"],1)
        self.assertAlmostEqual(m.loc["LSTM","RMSE_skill_vs_random_walk"],.5)
        self.assertAlmostEqual(m.loc["LSTM","direction_accuracy_pct"],100)


if __name__=="__main__":
    unittest.main()
