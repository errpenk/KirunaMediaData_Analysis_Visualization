"""Optional external translation for small, public inputs. Never used implicitly."""
import json
from urllib.parse import urlencode
from urllib.request import urlopen


def _segments(text):
    # The GET API limits a segment to 500 UTF-8 bytes.
    while text:
        segment = text.encode("utf-8")[:500].decode("utf-8", errors="ignore")
        if len(segment) < len(text):
            split = segment.rfind(" ")
            if split > len(segment) // 2:
                segment = segment[:split]
        text = text[len(segment):].lstrip()
        if segment.strip():
            yield segment.strip()


class MyMemoryTranslator:
    """Explicitly opt in to sharing source segments with MyMemory over HTTPS."""

    def translate_many(self, targets):
        results = {}
        remaining = 5000
        for text, language in targets.items():
            results[text] = ""
            if len(text) > remaining:
                continue
            parts = []
            for segment in _segments(text):
                remaining -= len(segment)
                query = urlencode({"q": segment, "langpair": f"{language}|en"})
                try:
                    with urlopen("https://api.mymemory.translated.net/get?" + query, timeout=12) as res:
                        data = json.loads(res.read(256 * 1024))
                    if not isinstance(data, dict) or data.get("quotaFinished") or str(data.get("responseStatus")) != "200":
                        if isinstance(data, dict) and (data.get("quotaFinished") or str(data.get("responseStatus")) == "429"):
                            remaining = 0
                        break
                    value = data["responseData"]["translatedText"]
                    if not isinstance(value, str) or not value.strip() or value.upper().startswith("MYMEMORY WARNING"):
                        break
                    parts.append(value.strip())
                except (OSError, ValueError, KeyError, TypeError):
                    # Stop after a transport failure. Do not log request URLs or partial text.
                    remaining = 0
                    break
                finally:
                    yield
            else:
                results[text] = " ".join(parts)
        return results
