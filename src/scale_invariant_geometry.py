"""
Scale-Invariant Geometric Analysis Engine for 50-Class ASL Recognition.

Normalizes all hand and body landmark measurements by:
1. palm_scale: Distance between wrist and middle finger MCP.
2. body_scale: Distance between shoulders (or head-to-torso).

Because all distances and extension ratios are divided by anatomical scales,
the resulting handshapes, spatial zones, and finger extension values are
strictly invariant to camera distance, user hand size, and positioning.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np


def pt_dist(p1, p2) -> float:
    """Euclidean distance in normalized 2D coordinates."""
    return float(((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2) ** 0.5)


def analyze_hand_geometry(hand_lms) -> Optional[Dict[str, float]]:
    """
    Extracts scale-invariant geometric metrics from a single hand's landmarks.
    All finger extensions and inter-finger distances are normalized by palm_scale.
    """
    if hand_lms is None or len(hand_lms) < 21:
        return None

    # Palm scale: Wrist (0) to Middle MCP (9)
    palm_scale = pt_dist(hand_lms[0], hand_lms[9])
    if palm_scale < 1e-4:
        return None

    # Finger Extensions (Distance from knuckle MCP to fingertip / palm_scale)
    thumb_ext = pt_dist(hand_lms[2], hand_lms[4]) / palm_scale
    index_ext = pt_dist(hand_lms[5], hand_lms[8]) / palm_scale
    mid_ext = pt_dist(hand_lms[9], hand_lms[12]) / palm_scale
    ring_ext = pt_dist(hand_lms[13], hand_lms[16]) / palm_scale
    pinky_ext = pt_dist(hand_lms[17], hand_lms[20]) / palm_scale

    # Fingertip Distances to Thumb Tip (4) / palm_scale
    d_index_thumb = pt_dist(hand_lms[8], hand_lms[4]) / palm_scale
    d_mid_thumb = pt_dist(hand_lms[12], hand_lms[4]) / palm_scale
    d_ring_thumb = pt_dist(hand_lms[16], hand_lms[4]) / palm_scale
    d_pinky_thumb = pt_dist(hand_lms[20], hand_lms[4]) / palm_scale

    # Spreads between adjacent fingertips
    spread_index_mid = pt_dist(hand_lms[8], hand_lms[12]) / palm_scale
    spread_mid_ring = pt_dist(hand_lms[12], hand_lms[16]) / palm_scale
    spread_ring_pinky = pt_dist(hand_lms[16], hand_lms[20]) / palm_scale

    # Primary Scale-Invariant Hand Shapes
    is_fist = (
        index_ext < 0.72
        and mid_ext < 0.72
        and ring_ext < 0.75
        and pinky_ext < 0.75
    )
    is_duck_beak = (
        index_ext > 0.52
        and mid_ext > 0.52
        and (d_index_thumb < 0.55 or d_mid_thumb < 0.55)
        and pinky_ext < 0.70
    )
    is_pointing = (
        index_ext > 0.78
        and mid_ext < 0.65
        and pinky_ext < 0.68
        and d_index_thumb > 0.65
    )
    is_v_sign = (
        index_ext > 0.72
        and mid_ext > 0.72
        and ring_ext < 0.65
        and pinky_ext < 0.65
        and spread_index_mid > 0.30
    )
    is_w_sign = (
        index_ext > 0.65
        and mid_ext > 0.65
        and ring_ext > 0.65
        and pinky_ext < 0.68
        and d_pinky_thumb < 0.60
    )
    is_flat_open = (
        index_ext > 0.68
        and mid_ext > 0.68
        and ring_ext > 0.68
        and pinky_ext > 0.68
        and d_index_thumb > 0.40
    )
    is_y_hand = (
        thumb_ext > 0.75
        and pinky_ext > 0.75
        and mid_ext < 0.65
        and ring_ext < 0.65
    )
    is_l_hand = (
        thumb_ext > 0.75
        and index_ext > 0.75
        and mid_ext < 0.65
        and ring_ext < 0.65
    )
    is_pinched = (
        d_index_thumb < 0.55
        and d_mid_thumb < 0.55
        and d_ring_thumb < 0.65
    )
    is_c_hand = (
        0.35 <= index_ext <= 0.80
        and 0.35 <= mid_ext <= 0.80
        and 0.25 <= d_index_thumb <= 0.80
        and not is_flat_open
        and not is_fist
    )

    return {
        "palm_scale": palm_scale,
        "wrist_x": hand_lms[0].x,
        "wrist_y": hand_lms[0].y,
        "mid_mcp_x": hand_lms[9].x,
        "mid_mcp_y": hand_lms[9].y,
        "index_ext": index_ext,
        "mid_ext": mid_ext,
        "ring_ext": ring_ext,
        "pinky_ext": pinky_ext,
        "thumb_ext": thumb_ext,
        "d_index_thumb": d_index_thumb,
        "d_mid_thumb": d_mid_thumb,
        "d_ring_thumb": d_ring_thumb,
        "d_pinky_thumb": d_pinky_thumb,
        "spread_index_mid": spread_index_mid,
        "spread_mid_ring": spread_mid_ring,
        "spread_ring_pinky": spread_ring_pinky,
        "is_fist": is_fist,
        "is_duck_beak": is_duck_beak,
        "is_pointing": is_pointing,
        "is_v_sign": is_v_sign,
        "is_w_sign": is_w_sign,
        "is_flat_open": is_flat_open,
        "is_y_hand": is_y_hand,
        "is_l_hand": is_l_hand,
        "is_pinched": is_pinched,
        "is_c_hand": is_c_hand,
    }


def analyze_spatial_zones(hand_geo: Dict, pose_lms) -> Dict[str, bool]:
    """
    Computes scale-invariant spatial zones (forehead, mouth/chin, ear, chest, neutral).
    All boundary thresholds are normalized by shoulder_scale.
    """
    if pose_lms is None or len(pose_lms) < 13:
        # Default neutral if pose unavailable
        return {
            "is_forehead": False,
            "is_mouth_chin": False,
            "is_ear_temple": False,
            "is_chest": True,
            "is_neutral": True,
        }

    nose = pose_lms[0]
    left_sh = pose_lms[11]
    right_sh = pose_lms[12]

    shoulder_scale = pt_dist(left_sh, right_sh)
    if shoulder_scale < 1e-3:
        shoulder_scale = hand_geo["palm_scale"] * 2.5

    mid_sh_x = (left_sh.x + right_sh.x) / 2.0
    mid_sh_y = (left_sh.y + right_sh.y) / 2.0

    chin_y = nose.y + 0.35 * (mid_sh_y - nose.y)
    forehead_y = nose.y - 0.20 * (mid_sh_y - nose.y)
    throat_bottom_y = mid_sh_y + 0.12 * shoulder_scale
    chest_bottom_y = mid_sh_y + 0.85 * shoulder_scale

    hand_x = hand_geo["wrist_x"]
    hand_y = hand_geo["wrist_y"]

    is_forehead = (hand_y <= chin_y) and (hand_y <= forehead_y + 0.15 * shoulder_scale)
    is_mouth_chin = (
        (hand_y > forehead_y)
        and (hand_y <= chin_y + 0.18 * shoulder_scale)
        and (abs(hand_x - nose.x) < 0.45 * shoulder_scale)
    )
    is_ear_temple = (
        (hand_y <= chin_y + 0.15 * shoulder_scale)
        and (abs(hand_x - nose.x) >= 0.30 * shoulder_scale)
    )
    is_throat = (
        (chin_y < hand_y <= throat_bottom_y)
        and (abs(hand_x - mid_sh_x) < 0.30 * shoulder_scale)
    )
    is_chest = (
        (mid_sh_y < hand_y <= chest_bottom_y)
        and (abs(hand_x - mid_sh_x) < 0.65 * shoulder_scale)
    )
    is_neutral = hand_y > chin_y

    return {
        "is_forehead": is_forehead,
        "is_mouth_chin": is_mouth_chin,
        "is_ear_temple": is_ear_temple,
        "is_throat": is_throat,
        "is_chest": is_chest,
        "is_neutral": is_neutral,
    }


def apply_scale_invariant_corroboration(
    probabilities: np.ndarray,
    classes: List[str],
    result
) -> np.ndarray:
    """
    Applies scale-invariant geometric corroboration across all 50 ASL vocabulary classes.
    Uses soft multiplicative corroboration to assist the 1D-CNN + BiLSTM model
    without destructively overwriting valid neural predictions.
    """
    if result is None:
        return probabilities

    hands = [h for h in [result.right_hand_landmarks, result.left_hand_landmarks] if h]
    if not hands:
        return probabilities

    probs = probabilities.copy()
    num_hands = len(hands)

    hand_geo = analyze_hand_geometry(hands[0])
    if hand_geo is None:
        return probabilities

    zones = analyze_spatial_zones(hand_geo, result.pose_landmarks)

    def idx(name: str) -> int:
        return classes.index(name) if name in classes else -1

    # ── Pre-fetch all 50 class indices ────────────────────────────────────────
    i_bad      = idx("bad");      i_better   = idx("better");   i_book     = idx("book")
    i_boy      = idx("boy");      i_close    = idx("close");    i_dad      = idx("dad")
    i_drink    = idx("drink");    i_every    = idx("every");    i_fine     = idx("fine")
    i_first    = idx("first");    i_food     = idx("food");     i_girl     = idx("girl")
    i_give     = idx("give");     i_go       = idx("go");       i_happy    = idx("happy")
    i_have     = idx("have");     i_hear     = idx("hear");     i_hello    = idx("hello")
    i_home     = idx("home");     i_hungry   = idx("hungry");   i_later    = idx("later")
    i_listen   = idx("listen");   i_look     = idx("look");     i_man      = idx("man")
    i_mom      = idx("mom");      i_morning  = idx("morning");  i_night    = idx("night")
    i_no       = idx("no");       i_now      = idx("now");      i_open     = idx("open")
    i_outside  = idx("outside");  i_please   = idx("please");   i_read     = idx("read")
    i_sad      = idx("sad");      i_same     = idx("same");     i_say      = idx("say")
    i_see      = idx("see");      i_sleep    = idx("sleep");    i_stay     = idx("stay")
    i_talk     = idx("talk");     i_thankyou = idx("thankyou"); i_thirsty  = idx("thirsty")
    i_tomorrow = idx("tomorrow"); i_wait     = idx("wait");     i_wake     = idx("wake")
    i_water    = idx("water");    i_where    = idx("where");    i_who      = idx("who")
    i_why      = idx("why");      i_yes      = idx("yes")

    G = hand_geo
    Z = zones

    # =========================================================================
    # 1. TWO-HANDED GESTURES (book, open, close, wait, read, morning, every, night, give, same)
    # =========================================================================
    if num_hands >= 2:
        # Penalize strictly single-handed face signs
        if i_sleep >= 0:    probs[i_sleep]    *= 0.05  # SLEEP is 1-handed face sign!
        if i_thirsty >= 0:  probs[i_thirsty]  *= 0.15  # THIRSTY is 1-handed throat sign!
        if i_say >= 0:      probs[i_say]      *= 0.15  # SAY is 1-handed chin sign!
        if i_sad >= 0:      probs[i_sad]      *= 0.30  # MORNING vs SAD separation

        # EVERY: two A-fists brushing downward knuckles
        if G["is_fist"]:
            if i_every >= 0:    probs[i_every]    *= 2.5
            if i_sleep >= 0:    probs[i_sleep]    *= 0.05
            if i_book >= 0:     probs[i_book]     *= 0.15

        # READ: non-dominant palm flat, dominant hand V-sign (two eyes) scanning it!
        elif G["is_v_sign"]:
            if i_read >= 0:     probs[i_read]     *= 2.6
            if i_book >= 0:     probs[i_book]     *= 0.20
            if i_see >= 0:      probs[i_see]      *= 0.25
            if i_look >= 0:     probs[i_look]     *= 0.25

        # FLAT OPEN TWO-HANDED SIGNS (book, open, close, morning)
        elif G["is_flat_open"]:
            # BOOK: Two flat hands opening like a book
            if i_book >= 0:     probs[i_book]     *= 2.4
            if i_open >= 0:     probs[i_open]     *= 2.0
            if i_close >= 0:    probs[i_close]    *= 2.0
            if i_morning >= 0:  probs[i_morning]  *= 1.8
            if i_wait >= 0:     probs[i_wait]     *= 0.20
            if i_sad >= 0:      probs[i_sad]      *= 0.15

        # WAIT: Two hands open with wiggling spread fingers (not flat-open, not fist)
        elif not G["is_flat_open"] and not G["is_fist"]:
            if i_wait >= 0:     probs[i_wait]     *= 2.4
            if i_book >= 0:     probs[i_book]     *= 0.20
            if i_morning >= 0:  probs[i_morning]  *= 0.20

        # GIVE: two flat-O hands extending forward
        elif G["is_pinched"] or G["is_duck_beak"]:
            if i_give >= 0:     probs[i_give]     *= 2.2
            if i_food >= 0:     probs[i_food]     *= 0.20

        # SAME: two parallel index fingers pointing together
        elif G["is_pointing"]:
            if i_same >= 0:     probs[i_same]     *= 2.5
            if i_go >= 0:       probs[i_go]       *= 0.20

        # NIGHT: dominant hand curving down over non-dominant forearm
        if i_night >= 0:
            probs[i_night] *= 1.8

    # =========================================================================
    # 2. SINGLE-HANDED GESTURES (num_hands == 1)
    # =========================================================================
    else:
        # Two-handed signs get penalized when only 1 hand is present
        if i_every >= 0:    probs[i_every]    *= 0.10  # EVERY requires two hands
        if i_book >= 0:     probs[i_book]     *= 0.15  # BOOK requires two hands
        if i_read >= 0:     probs[i_read]     *= 0.15  # READ requires two hands
        if i_morning >= 0:  probs[i_morning]  *= 0.20  # MORNING requires two hands
        if i_open >= 0:     probs[i_open]     *= 0.25  # OPEN requires two hands
        if i_close >= 0:    probs[i_close]    *= 0.25  # CLOSE requires two hands

        # ── ZONE: FOREHEAD (dad, boy, hello, man) ─────────────────────────────
        if Z["is_forehead"]:
            if G["is_flat_open"]:
                if i_dad >= 0:      probs[i_dad]      *= 2.6
                if i_mom >= 0:      probs[i_mom]      *= 0.05
                if i_boy >= 0:      probs[i_boy]      *= 0.20
                if i_girl >= 0:     probs[i_girl]     *= 0.05
                if i_please >= 0:   probs[i_please]   *= 0.05
            elif G["is_pinched"] or G["is_duck_beak"]:
                if i_boy >= 0:      probs[i_boy]      *= 2.6
                if i_dad >= 0:      probs[i_dad]      *= 0.15
                if i_girl >= 0:     probs[i_girl]     *= 0.05

        # ── ZONE: EAR / TEMPLE (hear, listen, why, wake) ──────────────────────
        elif Z["is_ear_temple"]:
            if G["is_pointing"]:
                if i_hear >= 0:     probs[i_hear]     *= 2.8
                if i_listen >= 0:   probs[i_listen]   *= 0.10
            elif G["is_flat_open"] or G["is_c_hand"]:
                if i_listen >= 0:   probs[i_listen]   *= 2.8
                if i_hear >= 0:     probs[i_hear]     *= 0.10

        # ── ZONE: MOUTH / CHIN (drink, mom, water, food, girl, say, thankyou) ─
        elif Z["is_mouth_chin"]:
            if G["is_c_hand"]:
                # DRINK vs MOM
                if i_drink >= 0:    probs[i_drink]    *= 2.8
                if i_mom >= 0:      probs[i_mom]      *= 0.06
                if i_water >= 0:    probs[i_water]    *= 0.10
                if i_food >= 0:     probs[i_food]     *= 0.10
                if i_please >= 0:   probs[i_please]   *= 0.05
            elif G["is_flat_open"]:
                if i_mom >= 0:      probs[i_mom]      *= 2.8
                if i_drink >= 0:    probs[i_drink]    *= 0.06
                if i_dad >= 0:      probs[i_dad]      *= 0.05
                if i_thankyou >= 0: probs[i_thankyou] *= 2.0
            elif G["is_w_sign"]:
                if i_water >= 0:    probs[i_water]    *= 2.8
                if i_drink >= 0:    probs[i_drink]    *= 0.08
                if i_mom >= 0:      probs[i_mom]      *= 0.08
            elif G["is_pinched"]:
                if i_food >= 0:     probs[i_food]     *= 2.8
                if i_drink >= 0:    probs[i_drink]    *= 0.08
                if i_give >= 0:     probs[i_give]     *= 0.10
            elif G["is_pointing"]:
                if i_say >= 0:      probs[i_say]      *= 2.6
                if i_thirsty >= 0:  probs[i_thirsty]  *= 0.10
                if i_mom >= 0:      probs[i_mom]      *= 0.08
            elif G["is_fist"]:
                if i_girl >= 0:     probs[i_girl]     *= 2.6
                if i_boy >= 0:      probs[i_boy]      *= 0.08

        # ── ZONE: THROAT (thirsty) ────────────────────────────────────────────
        elif Z["is_throat"]:
            if G["is_pointing"]:
                if i_thirsty >= 0:  probs[i_thirsty]  *= 2.8
                if i_please >= 0:   probs[i_please]   *= 0.06
                if i_go >= 0:       probs[i_go]       *= 0.15
                if i_say >= 0:      probs[i_say]      *= 0.10

        # ── ZONE: CHEST (please, happy, hungry, fine, sad, sleep) ─────────────
        elif Z["is_chest"]:
            if G["is_flat_open"]:
                if i_please >= 0:   probs[i_please]   *= 2.2
                if i_happy >= 0:    probs[i_happy]    *= 1.8
                if i_fine >= 0:     probs[i_fine]     *= 1.8
                if i_sad >= 0:      probs[i_sad]      *= 1.8
                if i_thirsty >= 0:  probs[i_thirsty]  *= 0.08
            elif G["is_c_hand"]:
                if i_hungry >= 0:   probs[i_hungry]   *= 2.5
                if i_please >= 0:   probs[i_please]   *= 0.15
            elif G["is_pinched"] or G["is_duck_beak"]:
                if i_sleep >= 0:    probs[i_sleep]    *= 2.2

        # ── NEUTRAL / GENERAL SIGNING SPACE (yes, no, go, now, stay, same, etc.)
        # Evaluated for ALL gestures in front of the body!
        if G["is_fist"]:
            # YES — fist nod in neutral space
            if i_yes >= 0:      probs[i_yes]      *= 2.6
            if i_no >= 0:       probs[i_no]       *= 0.10
            if i_go >= 0:       probs[i_go]       *= 0.10
            if i_please >= 0:   probs[i_please]   *= 0.10
            if i_have >= 0:     probs[i_have]     *= 0.30

        elif G["is_duck_beak"]:
            # NO — duck beak snap in neutral space
            if i_no >= 0:       probs[i_no]       *= 2.8
            if i_yes >= 0:      probs[i_yes]      *= 0.10
            if i_go >= 0:       probs[i_go]       *= 0.10
            if i_please >= 0:   probs[i_please]   *= 0.10
            if i_have >= 0:     probs[i_have]     *= 0.10

        elif G["is_pointing"]:
            # GO / WHERE / SEE
            if not Z["is_throat"] and not Z["is_mouth_chin"] and not Z["is_ear_temple"]:
                if i_go >= 0:       probs[i_go]       *= 2.6
                if i_where >= 0:    probs[i_where]    *= 2.0
                if i_thirsty >= 0:  probs[i_thirsty]  *= 0.10
                if i_please >= 0:   probs[i_please]   *= 0.05

        elif G["is_y_hand"]:
            # NOW / STAY / SAME
            if i_now >= 0:      probs[i_now]      *= 2.2
            if i_stay >= 0:     probs[i_stay]     *= 2.2
            if i_same >= 0:     probs[i_same]     *= 2.0
            if i_yes >= 0:      probs[i_yes]      *= 0.10
            if i_no >= 0:       probs[i_no]       *= 0.10

        elif G["is_l_hand"]:
            # LATER
            if i_later >= 0:    probs[i_later]    *= 2.5

        elif G["is_v_sign"]:
            # SEE / LOOK (single hand pointing forward)
            if i_see >= 0:      probs[i_see]      *= 2.2
            if i_look >= 0:     probs[i_look]     *= 2.2
            if i_read >= 0:     probs[i_read]     *= 0.20

        elif G["is_flat_open"]:
            # BAD / THANKYOU moving away in neutral
            if not Z["is_forehead"] and not Z["is_ear_temple"]:
                if i_bad >= 0:      probs[i_bad]      *= 2.0
                if i_thankyou >= 0: probs[i_thankyou] *= 1.8

    # ── Normalize ─────────────────────────────────────────────────────────────
    total = np.sum(probs)
    if total > 1e-6:
        probs = probs / total

    return probs
