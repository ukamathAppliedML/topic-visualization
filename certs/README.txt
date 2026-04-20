Place your corporate CA certificate bundle here as:

    certs/corp-ca-bundle.crt

utils.py checks this path automatically. Once the file exists,
the pipeline uses it as the SSL CA bundle — fixing CERTIFICATE_VERIFY_FAILED
errors from corporate proxies (ZScaler, Netskope, Cisco Umbrella, etc.)

To export your corporate CA from macOS Keychain:
    security export -t certs -f pemseq \
        -k /Library/Keychains/System.keychain \
        -o certs/corp-ca-bundle.crt

To export from Firefox (which has its own cert store):
    About:Preferences > Privacy & Security > View Certificates > Export
