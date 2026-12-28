# A second reader

`sightreel ask clip.mp4 -q "Why does the crowd cheer?"` cuts out the range you name, hands it with your question to a
model that takes video itself, and checks each thing the model claims against what sightreel measured at that time. It is
optional, and nothing is set up when you install.

> [!IMPORTANT]
> A reader that isn't on your machine gets a copy of the clip. sightreel refuses to send one unless you add
> `--allow-remote`.

Put a `readers.json` in `~/.config/sightreel/`, or point `SIGHTREEL_READERS` at one:

```json
{
  "default": "mine",
  "readers": {
    "mine": { "type": "cmd", "argv": ["python3", "my_reader.py"] },
    "local": {
      "type": "http",
      "url": "http://127.0.0.1:8000/v1/chat/completions",
      "model": "name-of-the-model",
      "key_env": "MY_KEY"
    }
  }
}
```

- `cmd` starts a program, writes one JSON object to its input (`clip`, `duration`, `question`, `reply_format`) and reads
  JSON from its output.
- `http` sends an OpenAI-style chat request with the clip as a `video_url` data URI. `key_env` names the environment
  variable that holds the key.

The reply looks like this, with times counted from the start of the cut-out clip:

```json
{
  "answer": "The door slams.",
  "claims": [{ "start": 1.2, "end": 1.4, "what": "a door slams", "kind": "sound" }]
}
```

sightreel prints what it measured beside each claim, such as `NO HIT here` or `NOTHING MOVES here`. The answer is an
opinion. The measurements are what you can lean on.
