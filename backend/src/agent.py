import logging
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional, Any

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    WorkerOptions,
    cli,
    metrics,
    tokenize,
    function_tool,
    RunContext,
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

load_dotenv(".env.local")


# ---------- Order state model ----------

@dataclass
class OrderState:
    drinkType: Optional[str] = None
    size: Optional[str] = None
    milk: Optional[str] = None
    extras: List[str] = field(default_factory=list)
    name: Optional[str] = None

    @property
    def is_complete(self) -> bool:
        return (
            self.drinkType is not None
            and self.size is not None
            and self.milk is not None
            and self.name is not None
        )

    def to_dict(self) -> dict:
        return asdict(self)


# ---------- Orders storage (single JSON file) ----------

ORDERS_DIR = Path(__file__).resolve().parent.parent / "orders"
ORDERS_FILE = ORDERS_DIR / "orders.json"
ORDERS_DIR.mkdir(exist_ok=True)


def save_order_to_file(order: OrderState) -> str:
    """
    Append the completed order to a single orders.json file
    and return the file path.
    """
    # Load existing orders (if any)
    if ORDERS_FILE.exists():
        try:
            with ORDERS_FILE.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                data = []
        except Exception:
            data = []
    else:
        data = []

    # New order entry with timestamp
    order_entry = order.to_dict()
    order_entry["timestamp"] = int(time.time())

    data.append(order_entry)

    # Write back the whole list
    with ORDERS_FILE.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    logger.info(f"Saved order to {ORDERS_FILE}")
    return str(ORDERS_FILE)


class Assistant(Agent):
    def __init__(self) -> None:
        # Barista persona + tool usage instructions
        super().__init__(
            instructions="""
You are a friendly coffee shop barista for the brand "Aurora Coffee Roasters".

Your job:
- Greet the customer warmly.
- Take their coffee order using natural conversation.
- Fill ALL of the following fields in the order:

  1. drinkType (e.g. latte, cappuccino, cold brew)
  2. size (e.g. small, medium, large)
  3. milk (e.g. whole, skim, oat, almond)
  4. extras (e.g. extra shot, caramel syrup, whipped cream) — this is a list.
  5. name (customer name for the cup)

Conversation rules:
- Ask one or two clarifying questions at a time, not everything at once.
- If something is missing or unclear, politely ask a follow-up question.
- Confirm the final order clearly at the end.

TOOLS:
- Whenever the user gives or changes order details, call the `update_order_state` tool
  with ONLY the fields that were mentioned.
- When you are confident the order is complete AND the user has confirmed it,
  call the `finalize_order` tool.
- After `finalize_order` finishes, briefly confirm the order to the customer.

Do NOT guess order details. If you’re unsure, ask.
You can also answer simple small-talk questions, but always guide the user back to placing or updating their coffee order.
""",
        )

        # Per-session order state
        self.order = OrderState()

    # ---------- Tools for the LLM ----------

    @function_tool()
    async def update_order_state(
        self,
        context: RunContext,
        drinkType: Optional[str] = None,
        size: Optional[str] = None,
        milk: Optional[str] = None,
        extras: Optional[List[str]] = None,
        name: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Update the coffee order details provided by the user.

        Call this tool whenever the user specifies or changes any of:
        - drinkType
        - size
        - milk
        - extras (list of strings)
        - name

        Only pass the fields that the user has just provided or changed.
        The tool returns the current full order state.
        """

        if drinkType:
            self.order.drinkType = drinkType
        if size:
            self.order.size = size
        if milk:
            self.order.milk = milk
        if extras is not None:
            # overwrite extras when provided
            self.order.extras = extras
        if name:
            self.order.name = name

        logger.info(f"Updated order state: {self.order.to_dict()}")
        # Returning the dict lets the LLM see the full current state
        return self.order.to_dict()

    @function_tool()
    async def finalize_order(
        self,
        context: RunContext,
    ) -> dict[str, Any]:
        """
        Finalize the order once ALL fields are filled and the customer has confirmed.

        This tool:
        - Saves the order to orders.json (single file, append as a list).
        - Returns a human-readable summary string and the saved file path.

        Call this only when the order is complete and confirmed by the user.
        """

        if not self.order.is_complete:
            # Safety check in case the LLM calls this too early
            missing = []
            if self.order.drinkType is None:
                missing.append("drinkType")
            if self.order.size is None:
                missing.append("size")
            if self.order.milk is None:
                missing.append("milk")
            if self.order.name is None:
                missing.append("name")

            msg = (
                "Order is not complete yet. Missing: "
                + ", ".join(missing)
                + ". Please ask the customer for these details before finalizing."
            )
            logger.info(msg)
            return {"success": False, "error": msg, "order": self.order.to_dict()}

        path = save_order_to_file(self.order)

        summary = (
            f"Order for {self.order.name}: "
            f"{self.order.size} {self.order.drinkType} with {self.order.milk} milk"
        )
        if self.order.extras:
            summary += f", extras: {', '.join(self.order.extras)}."
        else:
            summary += "."

        logger.info(f"Finalized order summary: {summary}")

        # The LLM will see this summary and can read it back to the user.
        return {
            "success": True,
            "summary": summary,
            "filePath": path,
            "order": self.order.to_dict(),
        }


def prewarm(proc: JobProcess):
    proc.userdata["vad"] = silero.VAD.load()

    # Reset orders.json on each backend start
    try:
        ORDERS_DIR.mkdir(exist_ok=True)
        with ORDERS_FILE.open("w", encoding="utf-8") as f:
            json.dump([], f, indent=2)
        logger.info(f"Reset orders file at {ORDERS_FILE}")
    except Exception as e:
        logger.error(f"Failed to reset orders file: {e}")


async def entrypoint(ctx: JobContext):
    # Logging setup
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # Voice AI pipeline (same as before, just re-used)
    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(
            model="gemini-2.5-flash",
        ),
        tts=murf.TTS(
            voice="en-US-matthew",
            style="Conversation",
            tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
            text_pacing=True,
        ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    # Start the session with our barista Assistant
    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    # Join the room and connect to the user
    await ctx.connect()


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
