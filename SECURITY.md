# Security policy

## Supported versions

| Version | Supported |
| --- | --- |
| `main` branch | Yes |
| Older branches or release tags without a newer fix | No |

## Reporting a vulnerability

Please report suspected vulnerabilities privately using GitHub private vulnerability reporting: open this repository, choose the **Security** tab and select **Report a vulnerability**. Do not open a public issue for a vulnerability.

Include a short description, the affected component or file, and steps to reproduce where possible. If possible, include the operating system and Python version. Please allow reasonable time for a fix before any public disclosure, and do not test with production data, other users' data or denial-of-service techniques.

## Scope

In scope: the local FastAPI service (`roadlab/api.py`), training and inference code (`roadlab/`), the web interface (`web/`), and maintainer-hosted components of this repository.

Out of scope: physical or social engineering, spam, third-party services, and reports on systems not owned by this project.

## Security notes for users

- The documented service binds to localhost and has no authentication. Do not expose it directly to the internet.
- Only load joblib files you trust. Pickle files can execute Python code.
- Share only synthetic or public sample inputs with the demo. Do not submit personal or sensitive accident records through public issues or pull requests.
