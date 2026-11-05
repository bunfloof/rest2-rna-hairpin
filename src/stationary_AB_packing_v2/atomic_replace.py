"""Bounded Windows replacement retry; no simulation or random-state access."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

DELAYS_SECONDS=(.05,.1,.2,.4,.8,1.6,2.,2.)
RETRY_WINERRORS=frozenset((5,32))

def atomic_bytes(path,payload):
    """Write bytes once, then retry only the identical os.replace operation.

    Hard failures retain the temporary file and any old destination. Retry/error
    evidence is append-only and separate from the scientific JSON. A journal
    failure is itself fatal; it never causes replacement or data serialization
    to be repeated. The maximum requested sleep is 7.15 seconds (nine attempts).
    """
    if not isinstance(payload,bytes):raise TypeError('atomic_bytes requires pre-serialized bytes')
    destination=Path(path);temporary=destination.with_suffix(destination.suffix+'.tmp')
    temporary.write_bytes(payload)
    started=time.monotonic();failures=[]
    def journal(status,attempts):
        record=dict(status=status,destination=str(destination),temporary=str(temporary),
            utc=datetime.now(timezone.utc).isoformat(),payload_bytes=len(payload),payload_sha256=hashlib.sha256(payload).hexdigest(),
            attempts=attempts,failures=failures,elapsed_seconds=time.monotonic()-started,
            maximum_attempts=9,maximum_requested_backoff_seconds=sum(DELAYS_SECONDS),
            serialization_and_temporary_write_count=1)
        evidence=destination.with_name(destination.name+'.replace_retry.jsonl')
        with evidence.open('ab') as stream:
            stream.write((json.dumps(record,sort_keys=True,allow_nan=False)+'\n').encode('utf8'))
    for index in range(len(DELAYS_SECONDS)+1):
        try:
            os.replace(temporary,destination)
        except OSError as error:
            retryable=os.name=='nt' and getattr(error,'winerror',None) in RETRY_WINERRORS
            failures.append(dict(attempt=index+1,error_type=type(error).__name__,error=str(error),
                winerror=getattr(error,'winerror',None),errno=error.errno,retryable=retryable,
                elapsed_seconds=time.monotonic()-started))
            if not retryable or index==len(DELAYS_SECONDS):
                journal('REPLACE_FAILED_EXHAUSTED' if retryable else 'REPLACE_FAILED_NONRETRYABLE',index+1)
                raise
            time.sleep(DELAYS_SECONDS[index])
        else:
            if failures:journal('REPLACE_SUCCEEDED_AFTER_RETRY',index+1)
            return
