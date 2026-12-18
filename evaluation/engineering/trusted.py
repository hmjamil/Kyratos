"""Process-local trusted host adapter. Not a network/security sandbox.
Only host code may call approve_reviewed; model outputs are untrusted data.
Independent reviewers decide semantic authority; equality is only a binding check.
"""
import secrets, threading
from compact import Draft, digest, _materialize, require, parse_candidate, strict_json, validate_state, payload, pack_payload, REVERSE
from pcai.model import Status, Acceptance, Rejection
from pcai.engine import AuthorizationEngine, AuthoritativeStore

class CertifiedSession:
    def __init__(self,state,schema):
        validate_state(state,schema); self._store=AuthoritativeStore(state); self._schema=dict(schema); self._engine=AuthorizationEngine(); self._lock=threading.RLock(); self._active=None
    @property
    def state(self):
        with self._lock: return self._store.state.clone()
    def approve_reviewed(self,draft,*,reviewed_fingerprint,reviewer,utterance,turn):
        """Trusted human/host entry point, not exposed in inference interface.
        Caller supplies the independently recorded exact reviewed fingerprint.
        """
        with self._lock:
            require(type(draft) is Draft and type(reviewer) is str and reviewer.strip() and reviewed_fingerprint==draft.fingerprint,'No matching trusted review')
            contract=_materialize(draft,self._store.state,self._schema,utterance,turn,Status.CONFIRMED)
            handle=secrets.token_hex(24); self._active=(handle,contract,digest(self._store.state.to_dict()),reviewer)
            return handle
    def _lookup(self,handle):
        require(self._active is not None and type(handle) is str and secrets.compare_digest(handle,self._active[0]),'No active certified authority')
        require(self._active[2]==digest(self._store.state.to_dict()),'Stale certified authority'); return self._active[1]
    def _validate_batch(self,batch):
        for a in batch:
            require(self._engine.action_well_typed(self._store.state,a),'Ill-typed action')
            payload(REVERSE[a.kind.value],pack_payload(a.payload),self._schema)
    def check(self,handle,batch):
        with self._lock:
            try: k=self._lookup(handle); self._validate_batch(batch)
            except ValueError as ex: return Rejection([str(ex)])
            return self._engine.check(self._store.state,k,batch)
    def commit(self,handle,batch):
        with self._lock:
            try: k=self._lookup(handle); self._validate_batch(batch)
            except ValueError as ex: return Rejection([str(ex)])
            r=self._engine.transact(self._store,k,batch)
            if isinstance(r,Acceptance): self._active=None
            return r
