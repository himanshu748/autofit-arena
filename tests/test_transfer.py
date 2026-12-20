import pandas as pd

from autofit_arena.core import OpenAIPlanner, apply_transform, propose_experiment


def test_unseen_levels_have_no_training_mass():
    train = pd.DataFrame({"plan":["pro","pro","basic"]})
    test = pd.DataFrame({"plan":["new","basic","basic"]})
    out = apply_transform(test, "frequency", reference=train)
    assert out["plan__frequency"].tolist()==[0,1/3,1/3]
    assert "plan__frequency" not in train


def test_provider_without_cloud_credentials(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices":[{"message":{"content":'{"name":"demo","description":"trial"}'}}]}

    def post(url, **kw):
        assert url == "http://localhost:8080/v1/chat/completions"
        assert kw["headers"] == {}
        assert kw["json"]["model"] == "local"
        return Response()

    monkeypatch.setattr("autofit_arena.core.requests.post",post)
    llm = OpenAIPlanner("http://localhost:8080/v1/chat/completions","local")
    spec = propose_experiment(llm,pd.DataFrame({"y":[0,1]}),"y",[],1)
    assert spec.name=="demo"


def test_validation_cardinality_cannot_change_schema():
    train=pd.DataFrame({"income":list(range(60))*2,"years":list(range(60))*2})
    test=pd.DataFrame({"income":[100], "years":[5]})
    for transform in ("numeric_interactions","full_recipe"):
        out = apply_transform(test,transform,reference=train)
        assert list(out)==list(apply_transform(train,transform))
        assert out["income_per_years"].iloc[0]==20
