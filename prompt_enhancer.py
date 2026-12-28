"""Improve image prompts with a Groq language model.

Groq does not create images. It only rewrites the text sent to the image model.
"""

from groq import AuthenticationError, Groq, RateLimitError

GROQ_MODEL = "openai/gpt-oss-20b"

INSTRUCTIONS = (
    "You write prompts for text-to-image models. Rewrite the user's idea as one "
    "vivid prompt of at most 60 words. Keep every subject and detail they gave, and "
    "add setting, lighting, composition and mood. If they name an art style, keep "
    "it; otherwise do not choose one. Reply with the prompt only."
)


class EnhanceError(Exception):
    """A failure with a message that can be shown to the user."""


def enhance_prompt(api_key: str, prompt: str) -> str:
    if not api_key:
        raise EnhanceError("No Groq API key was given.")
    try:
        response = Groq(api_key=api_key, timeout=30).chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": INSTRUCTIONS},
                {"role": "user", "content": prompt},
            ],
            reasoning_effort="low",
            max_completion_tokens=1000,
        )
    except AuthenticationError as error:
        raise EnhanceError("Your Groq API key is invalid.") from error
    except RateLimitError as error:
        raise EnhanceError("Your Groq rate limit is reached.") from error
    except Exception as error:
        raise EnhanceError(f"Groq failed ({type(error).__name__}).") from error

    improved = (response.choices[0].message.content or "").strip().strip('"').strip()
    if not improved:
        raise EnhanceError("Groq returned an empty prompt.")
    return improved
