"""
============================================================
  SnapAnnotator — Day 12 (BuildCored Orcas Challenge)
============================================================
WHAT THIS PROGRAM DOES (Plain English):
  1. Opens your webcam in a window
  2. When you press SPACE → takes a snapshot of what the camera sees
  3. Sends that snapshot to a local AI model called "moondream"
     (running privately on YOUR computer via ollama — no internet needed)
  4. The AI returns a description + a numbered list of objects it sees
  5. Those object labels appear on screen
  6. You can press 1–9 to ask a follow-up question about any object
  7. You can also CLICK anywhere on the screen to ask the AI what's there

HARDWARE CONCEPT — Vision Inference Pipeline:
  Real embedded AI systems (Jetson Nano, Raspberry Pi + Coral) do this:
  SENSOR → ISP → MEMORY → INFERENCE → ACTION
  ↑camera   ↑process ↑store   ↑model      ↑display/alert
  This code mirrors that exact pipeline on your laptop.

CONTROLS:
  SPACE     → capture & analyze frame
  1–9       → ask follow-up about object N
  Click     → ask about the spot you clicked
  q         → quit

PREREQUISITES:
  - ollama running in another terminal:  ollama serve
  - moondream pulled:                    ollama pull moondream
  - This venv active:                    source snapenv/bin/activate
============================================================
"""

# ============================================================
# IMPORTS — Loading the libraries we need
# ============================================================

import cv2          # OpenCV: lets us access the webcam and draw on video frames
import requests     # Lets us send HTTP requests to the ollama local server
import base64       # Converts image bytes into a text string (so we can send it in JSON)
import tempfile     # Creates temporary files (we save the frame, send it, then delete)
import os           # File system operations (deleting temp files, etc.)
import sys          # System-level stuff like sys.exit() to stop the program
import time         # For timing how long the AI takes to respond
import json         # For reading/writing JSON data (ollama talks in JSON)
import re           # Regular expressions: helps us parse the AI's text response


# ============================================================
# CONFIGURATION — All tunable settings in one place
# ============================================================

# The name of the AI model we're using (must match what ollama has installed)
MODEL = "moondream"

# The local ollama server address — it runs on your Mac as a background service
OLLAMA_URL = "http://localhost:11434/api/generate"

# Maximum pixel dimension before resizing the image.
# Smaller = faster inference but less detail. 512 is a good balance.
MAX_IMAGE_SIZE = 512

# How many seconds to wait for the AI before giving up
TIMEOUT_SECONDS = 90

# Color used for drawing text on the video frame (in BGR format — OpenCV uses Blue,Green,Red)
COLOR_GREEN  = (0, 255, 0)
COLOR_WHITE  = (255, 255, 255)
COLOR_YELLOW = (0, 255, 255)
COLOR_RED    = (0, 0, 255)


# ============================================================
# STEP 1 — CHECK THAT OLLAMA + MOONDREAM ARE READY
# ============================================================

def check_setup():
    """
    Before doing anything, confirm that:
    - ollama is running (it's a local server)
    - moondream model is downloaded
    If either is missing, print a helpful error and stop.
    """
    print("\n🔍 Checking ollama + moondream setup...")
    try:
        # Ask ollama's REST API to list all downloaded models
        # This is like visiting http://localhost:11434/api/tags in a browser
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        data = response.json()

        # 'models' is a list of dicts like [{"name": "moondream:latest", ...}, ...]
        model_names = [m["name"].lower() for m in data.get("models", [])]

        if not any("moondream" in name for name in model_names):
            print("❌ moondream model not found in ollama.")
            print("   Fix: ollama pull moondream  (~800 MB, takes a few minutes)")
            sys.exit(1)

        print("✅ moondream is ready!\n")

    except requests.exceptions.ConnectionError:
        # This means ollama isn't running at all
        print("❌ Cannot connect to ollama.")
        print("   Fix: Open a new Terminal tab and run:  ollama serve")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Unexpected error checking ollama: {e}")
        sys.exit(1)


# ============================================================
# STEP 2 — RESIZE AND ENCODE THE IMAGE
# ============================================================

def resize_frame(frame):
    """
    Resize the webcam frame so it's not too large.
    WHY: Sending a huge 1920x1080 image to the AI is slow.
         Resizing to 512px on the longest side makes it fast
         while keeping enough detail for the model to understand.

    INPUT:  frame = a NumPy array (the raw webcam image from OpenCV)
    OUTPUT: frame = resized NumPy array
    """
    h, w = frame.shape[:2]  # shape = (height, width, color_channels)
    scale = MAX_IMAGE_SIZE / max(h, w)  # How much to shrink

    if scale < 1.0:  # Only shrink, never enlarge
        new_w = int(w * scale)
        new_h = int(h * scale)
        frame = cv2.resize(frame, (new_w, new_h))

    return frame


def frame_to_base64(frame):
    """
    Convert an OpenCV frame (NumPy array) → base64 string.

    WHY: The ollama API accepts images as base64-encoded strings inside JSON.
         Base64 is just a way to represent binary data (like image bytes)
         as plain text characters, so it can travel in a JSON payload.

    INPUT:  frame = NumPy array (image)
    OUTPUT: string like "iVBORw0KGgoAAAANS..." (the image encoded as text)
    """
    # Step A: Encode the frame as JPEG bytes (compressed image format)
    success, buffer = cv2.imencode(".jpg", frame)
    if not success:
        raise RuntimeError("Failed to encode frame as JPEG")

    # Step B: Convert those bytes to a base64 string
    # .tobytes()   → raw bytes
    # base64.b64encode() → base64 bytes
    # .decode("utf-8") → base64 string
    base64_str = base64.b64encode(buffer.tobytes()).decode("utf-8")
    return base64_str


# ============================================================
# STEP 3 — SEND IMAGE + PROMPT TO THE AI MODEL
# ============================================================

def query_vlm(frame, prompt):
    """
    Send an image (frame) and a text prompt to moondream via ollama.
    Wait for the response and return the model's text answer.

    VLM = Vision Language Model (a model that understands BOTH images AND text)

    INPUT:  frame  = NumPy array (the webcam image)
            prompt = string (your question or instruction for the AI)
    OUTPUT: string (the AI's text response)
    """
    # Resize the frame first (faster inference)
    resized = resize_frame(frame)

    # Convert to base64 string (what the API expects)
    img_b64 = frame_to_base64(resized)

    # Build the JSON payload for the ollama API
    # This is like filling out a form: model name, prompt, and the image
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "images": [img_b64],   # ollama accepts a list of base64 images
        "stream": False,       # False = wait for the full response before returning
        "options": {
            "temperature": 0.3,   # Lower = more focused/deterministic answers
                                  # Higher = more creative but less structured
        }
    }

    try:
        # Send a POST request to ollama's local API endpoint
        # Think of it like pressing "Submit" on a web form
        response = requests.post(
            OLLAMA_URL,
            json=payload,            # Automatically converts dict → JSON string
            timeout=TIMEOUT_SECONDS  # Give up if it takes too long
        )

        # Parse the JSON response back into a Python dict
        result = response.json()

        # The AI's actual text is in result["response"]
        return result.get("response", "").strip()

    except requests.exceptions.Timeout:
        return "[The model took too long to respond. Try resizing smaller or restarting ollama.]"
    except Exception as e:
        return f"[Error talking to ollama: {e}]"


# ============================================================
# STEP 4 — THE AI PROMPTS (what we ask the model)
# ============================================================

# MAIN PROMPT: What we ask when the user presses SPACE
# This prompt is carefully worded to get a STRUCTURED, parseable response.
# "Structured" means we can reliably extract object names from it.
DESCRIBE_PROMPT = (
    "Analyze this image carefully. "
    "First, write one sentence describing the overall scene. "
    "Then list the main objects you can see, using this exact format:\n"
    "OBJECTS:\n"
    "1. [object name]\n"
    "2. [object name]\n"
    "3. [object name]\n"
    "List between 3 and 6 objects maximum. "
    "Be specific (e.g. 'white coffee mug' not just 'cup'). "
    "Only list objects you are confident about."
)

# LOCATION PROMPT: When the user clicks on the frame
# {x_pct} and {y_pct} are filled in with the actual click position
LOCATION_PROMPT_TEMPLATE = (
    "Look at the region around {x_pct}% from the left and {y_pct}% from the top of this image. "
    "What specific object or area is there? Describe it in 1–2 sentences."
)

# FOLLOW-UP PROMPT: When the user presses 1–9 to ask about an object
# {obj} is filled in with the object name
FOLLOWUP_PROMPT_TEMPLATE = (
    "Focus on the {obj} visible in this image. "
    "Tell me: (1) what it looks like, (2) its approximate location in the frame, "
    "and (3) one interesting fact about it. Keep the answer to 3 sentences."
)


# ============================================================
# STEP 5 — PARSE THE AI'S RESPONSE INTO A CLEAN OBJECT LIST
# ============================================================

def parse_object_list(text):
    """
    Extract just the object names from the AI's response.

    The AI returns something like:
      "There is a person sitting at a desk. \nOBJECTS:\n1. laptop\n2. coffee mug\n3. book"

    We want just: ["laptop", "coffee mug", "book"]

    INPUT:  text = full response string from the AI
    OUTPUT: list of strings (object names only)
    """
    objects = []

    # STRATEGY 1: Look for the "OBJECTS:" section we asked for
    if "OBJECTS:" in text.upper():
        # Split at "OBJECTS:" and take everything after it
        after_objects = re.split(r"OBJECTS:", text, flags=re.IGNORECASE)[-1]

        # Now scan each line for numbered items
        for line in after_objects.split("\n"):
            line = line.strip()
            # Match lines like "1. laptop" or "2. coffee mug"
            match = re.match(r"^\d+\.\s*(.+)$", line)
            if match:
                obj_name = match.group(1).strip()  # group(1) = the captured text
                # Remove common filler words
                obj_name = re.sub(r"\[|\]", "", obj_name)
                if obj_name and len(obj_name) > 1:
                    objects.append(obj_name)

    # STRATEGY 2 (fallback): No "OBJECTS:" header, just look for any numbered lines
    if not objects:
        for line in text.split("\n"):
            line = line.strip()
            match = re.match(r"^[*•\-]?\s*\d+[.)]\s*(.+)$", line)
            if match:
                obj_name = match.group(1).strip()
                if obj_name and len(obj_name) > 1:
                    objects.append(obj_name)

    # STRATEGY 3 (last resort): Just split the text into lines and use non-empty ones
    if not objects:
        lines = [l.strip() for l in text.split("\n") if l.strip() and len(l.strip()) > 2]
        objects = lines[:6]

    return objects[:9]  # Cap at 9 so user can press keys 1–9


# ============================================================
# STEP 6 — DRAW THE HUD (Heads-Up Display) ON THE FRAME
# ============================================================

def draw_hud(display_frame, objects, status_text):
    """
    Draw text overlays onto the video frame shown on screen.
    This is like a video game HUD — instructions + object list.

    INPUT:  display_frame = the frame to draw on (modified in place)
            objects       = list of detected object names
            status_text   = one-line status message at the top
    """
    h, w = display_frame.shape[:2]

    # Draw a semi-transparent dark bar at top for readability
    overlay = display_frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 30), (0, 0, 0), -1)  # -1 = filled rectangle
    cv2.addWeighted(overlay, 0.5, display_frame, 0.5, 0, display_frame)
    # addWeighted blends two images: alpha * src1 + beta * src2 + gamma

    # Draw status message at the top of the frame
    cv2.putText(
        display_frame,
        status_text,
        (10, 20),                    # (x, y) position — top-left of text
        cv2.FONT_HERSHEY_SIMPLEX,   # Font style
        0.55,                        # Font scale (size)
        COLOR_YELLOW,                # Text color in BGR
        1,                           # Thickness in pixels
        cv2.LINE_AA                  # Anti-aliasing for smoother text
    )

    # Draw each detected object as a labeled line on the left side
    for i, obj in enumerate(objects):
        y_pos = 55 + i * 28  # Stacked vertically, 28px apart

        # Small colored box as a bullet point
        cv2.rectangle(display_frame,
                      (10, y_pos - 14), (26, y_pos + 4),
                      COLOR_GREEN, -1)

        # Number inside the box
        cv2.putText(display_frame, str(i + 1),
                    (13, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 0, 0), 1, cv2.LINE_AA)

        # Object name next to the box
        cv2.putText(display_frame, obj,
                    (32, y_pos), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, COLOR_WHITE, 1, cv2.LINE_AA)

    # Bottom instruction bar
    instructions = "SPACE=snap | 1-9=follow-up | click=ask location | q=quit"
    cv2.putText(display_frame, instructions,
                (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (180, 180, 180), 1, cv2.LINE_AA)


# ============================================================
# STEP 7 — MOUSE CLICK HANDLER
# ============================================================

# We need a way to pass click data from the mouse callback to the main loop.
# Python's mutable dict works as a simple "shared memory" between callbacks.
click_data = {"clicked": False, "x": 0, "y": 0}


def on_mouse_click(event, x, y, flags, param):
    """
    This function is called automatically by OpenCV whenever the user
    does anything with the mouse in the video window.

    We only care about LEFT button clicks (cv2.EVENT_LBUTTONDOWN).
    When one happens, we record the click position so the main loop
    can pick it up.

    INPUT:  event = what mouse event happened (click, move, scroll, etc.)
            x, y  = pixel coordinates of the mouse cursor
            flags, param = extra info (we don't need them here)
    """
    if event == cv2.EVENT_LBUTTONDOWN:
        click_data["clicked"] = True
        click_data["x"] = x
        click_data["y"] = y
        print(f"\n🖱️  Click detected at pixel ({x}, {y})")


# ============================================================
# STEP 8 — MAIN LOOP
# ============================================================

def main():
    """
    The heart of the program:
    1. Open the webcam
    2. Show live video in a window
    3. Listen for keypresses and mouse clicks
    4. When triggered, send frame to AI and show results
    """

    # --- First, verify everything is set up ---
    check_setup()

    # --- Open webcam ---
    # cv2.VideoCapture(0) = first webcam (built-in camera on MacBook)
    # If that fails, try index 1 (an external USB camera)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("❌ No webcam found. Make sure your camera isn't used by another app.")
        sys.exit(1)

    print("=" * 52)
    print("  📸  SnapAnnotator — Day 12")
    print("=" * 52)
    print("  SPACE   → capture & analyze")
    print("  1–9     → follow-up about object N")
    print("  Click   → ask about that spot")
    print("  q       → quit")
    print("=" * 52 + "\n")

    # --- Create the display window ---
    window_name = "SnapAnnotator — Day 12"
    cv2.namedWindow(window_name)

    # Register our mouse click function with this window
    # Now whenever the user clicks inside this window, on_mouse_click() is called
    cv2.setMouseCallback(window_name, on_mouse_click)

    # --- State variables — remember things between frames ---
    last_objects = []       # List of object names from the last analysis
    last_frame = None       # The last captured frame (used for follow-ups & clicks)
    status_text = "Press SPACE to capture and analyze a frame"
    description = ""        # The full AI description

    # ============================================================
    # MAIN VIDEO LOOP — runs continuously until user presses 'q'
    # ============================================================
    while True:

        # --- Read one frame from the webcam ---
        # ret = True if the frame was captured successfully
        # frame = the actual image as a NumPy array (height x width x 3 colors)
        ret, frame = cap.read()
        if not ret:
            print("⚠️  Failed to read from webcam. Exiting.")
            break

        # --- Create a copy of the frame to draw the HUD on ---
        # We draw on 'display', not 'frame', so the raw frame stays clean
        # (we'll send the clean frame to the AI, not the one with text drawn on it)
        display = frame.copy()

        # Draw all HUD elements on the display copy
        draw_hud(display, last_objects, status_text)

        # Show the display frame in the window
        cv2.imshow(window_name, display)

        # --- Wait for a keypress (1ms timeout so the loop keeps running) ---
        # waitKey(1) returns -1 if no key is pressed, otherwise the ASCII code
        key = cv2.waitKey(1) & 0xFF   # & 0xFF masks to 8 bits (fixes some edge cases)

        # ---- QUIT ----
        if key == ord('q'):
            print("\n👋 Quitting SnapAnnotator. See you at Day 13!")
            break

        # ---- CAPTURE & ANALYZE (SPACE key) ----
        elif key == ord(' '):
            last_frame = frame.copy()  # Save the clean frame for later follow-ups
            print("\n📸 Frame captured! Sending to moondream...")
            status_text = "⏳ Analyzing... (this takes a few seconds)"
            # Show the "analyzing" status immediately before blocking on AI
            draw_hud(display, last_objects, status_text)
            cv2.imshow(window_name, display)
            cv2.waitKey(1)  # Force the window to update

            # Time the inference so we know how fast/slow it is
            start_time = time.time()

            # Send the frame and our structured prompt to moondream
            response = query_vlm(last_frame, DESCRIBE_PROMPT)

            elapsed = time.time() - start_time

            # Print the raw response so you can see what the AI actually said
            print(f"\n⚡ Response in {elapsed:.1f}s:\n")
            print("─" * 40)
            print(response)
            print("─" * 40)

            description = response

            # Parse the response to extract the object list
            last_objects = parse_object_list(response)

            if last_objects:
                print("\n📋 Detected objects:")
                for i, obj in enumerate(last_objects):
                    print(f"   {i+1}. {obj}")
                print("\nPress 1–9 to ask a follow-up, or click on the frame.\n")
                status_text = f"✅ Done ({elapsed:.1f}s) | Press 1-9 or click for follow-up"
            else:
                print("⚠️  Couldn't parse objects — see raw response above.")
                status_text = "⚠️  Analysis done, but no objects parsed. Try again."

        # ---- FOLLOW-UP QUERY (keys 1–9) ----
        elif ord('1') <= key <= ord('9'):
            idx = key - ord('1')   # '1' → 0, '2' → 1, etc.

            if last_frame is None:
                print("⚠️  No frame captured yet. Press SPACE first.")

            elif idx < len(last_objects):
                obj = last_objects[idx]
                print(f"\n🔍 Follow-up about: '{obj}'")
                status_text = f"⏳ Asking about '{obj}'..."

                # Fill in the template with the selected object name
                followup_prompt = FOLLOWUP_PROMPT_TEMPLATE.format(obj=obj)

                start_time = time.time()
                answer = query_vlm(last_frame, followup_prompt)
                elapsed = time.time() - start_time

                print(f"\n⚡ Answer ({elapsed:.1f}s):\n")
                print("─" * 40)
                print(answer)
                print("─" * 40 + "\n")

                status_text = f"'{obj}' → answered ({elapsed:.1f}s) | SPACE=new capture"
            else:
                print(f"⚠️  No object at index {idx + 1}. Only {len(last_objects)} objects detected.")

        # ---- MOUSE CLICK — ask about a location ----
        # This runs every frame to check if a click happened
        if click_data["clicked"] and last_frame is not None:
            click_data["clicked"] = False   # Reset the flag so we don't process it twice

            # Convert pixel coordinates to percentages
            # This makes the prompt location-independent of resolution
            frame_h, frame_w = last_frame.shape[:2]
            x_pct = int(click_data["x"] / frame_w * 100)
            y_pct = int(click_data["y"] / frame_h * 100)

            print(f"\n🔍 Asking about location ({x_pct}% from left, {y_pct}% from top)...")
            status_text = f"⏳ Asking about click location ({x_pct}%, {y_pct}%)..."

            # Fill in the template with the click position
            location_prompt = LOCATION_PROMPT_TEMPLATE.format(
                x_pct=x_pct, y_pct=y_pct
            )

            start_time = time.time()
            answer = query_vlm(last_frame, location_prompt)
            elapsed = time.time() - start_time

            print(f"\n⚡ Answer ({elapsed:.1f}s):\n")
            print("─" * 40)
            print(answer)
            print("─" * 40 + "\n")

            status_text = f"Click answered ({elapsed:.1f}s) | SPACE=new capture"

        elif click_data["clicked"] and last_frame is None:
            click_data["clicked"] = False
            print("⚠️  Press SPACE to capture a frame first, then click.")

    # ============================================================
    # CLEANUP — always release resources when done
    # ============================================================
    cap.release()           # Release the webcam so other apps can use it
    cv2.destroyAllWindows() # Close all OpenCV windows


# ============================================================
# ENTRY POINT
# ============================================================
# This is Python convention: only run main() if this file is
# executed directly (not imported as a module by another script).
if __name__ == "__main__":
    main()