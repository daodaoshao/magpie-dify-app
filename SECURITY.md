# Security

## Reporting

Please report a vulnerability through GitHub's private vulnerability reporting
for this repository, or open an issue that describes the affected behavior
without including a live API key, conversation, or other private data.

## Credential handling

- The Dify application API key is entered through Magpie's sign-in flow and is
  stored by Magpie in its own authentication store. The plugin does not copy it
  into this repository, its options, logs, or generated responses.
- The API key is sent only to the API Base URL configured for that account. The
  built-in example `https://api.dify.ai/v1` is only the fallback when the user
  leaves the URL blank.
- HTTPS is recommended for remote Dify servers. Plain HTTP is allowed because
  self-hosted/local deployments commonly use it; a plain-HTTP remote URL sends
  the key unencrypted.
- Prompts, replies, and authorization headers are not logged by the plugin.

## Supported surface

The plugin intentionally adapts text chat only. It does not forward tools,
images, audio, or arbitrary URLs from a request. The configured Dify API Base
URL is treated as a trusted user setting.
