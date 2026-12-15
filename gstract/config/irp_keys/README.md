# IRP signing keys

`synthetic_irp_private.pem` is a **synthetic test key**. It is not a secret and
protects nothing: the generator uses it to sign the fake e-invoice QR codes in
the benchmark, and rule R9 verifies those signatures with its public half.
It is committed so that the same seed reproduces the same dataset byte for byte.

To verify real e-invoices, add the Invoice Registration Portal's public key(s)
here as `*.pem` (SubjectPublicKeyInfo). Every key in this folder is tried, so a
key rotation only needs a new file.

In a deployment, mount a folder of keys and set `GSTRACT_IRP_KEYS_DIR` to it. That folder
replaces this one, so copy the synthetic key into it too if the benchmark should still verify.
