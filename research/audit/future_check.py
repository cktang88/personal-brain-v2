import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
import numpy as np, pandas as pd
from brain.data import fetch
from brain.evaluate import interval, mse, method, selected
from brain.select import configuration
from brain.session import unseen_task
from studies.future.panel import FILES, HERE, source
panel, ids, direct, _, h, order, items, t = source()
cfg = configuration("twin", False); task = selected(unseen_task(panel, items), cfg)
obs = order[:16]
sel = task.predict(obs, h[:, obs], method(cfg, 16)); pr = task.predict(obs, h[:, obs], "prior")
y = pd.read_csv(fetch("followup.csv", FILES), skiprows=[1, 2], usecols=["TWIN_ID", *items.index]).set_index("TWIN_ID").loc[ids, items.index].to_numpy(float)
yd = y[np.ix_(direct, t)]
llm = pd.read_csv(HERE / "forecasts.csv", header=None, index_col=0).to_numpy()
print("direct subset: prior - selected gain", interval(mse(yd, pr[np.ix_(direct, t)]) - mse(yd, sel[np.ix_(direct, t)])))
print("direct subset: prior - LLM gain", interval(mse(yd, pr[np.ix_(direct, t)]) - mse(yd, llm)))
mu = y.mean(0); print("follow-up prior quality: corr", np.corrcoef(items.prior, mu)[0, 1], "rmse", np.sqrt(((items.prior - mu) ** 2).mean()), "bias", (items.prior - mu).mean())
print("oracle in-sample mean MSE (all 305x38)", np.mean(mse(y, np.broadcast_to(mu, y.shape))), "prior", np.mean(mse(y, pr)))
