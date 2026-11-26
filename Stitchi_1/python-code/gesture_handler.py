""" Stitchi 1.0

Gesture state and gesture-trigger recognition.

GestureDetector interprets hand landmarks and pose information. It detects
open/closed-hand transitions for grabbing and releasing GUI instruments, and
recognizes additional control gestures such as showing information, clearing
the GUI, changing the display mode, or terminating the application. It uses
buffering and timing to reduce unstable or accidental triggers. main.py feeds
it landmarks and applies the resulting events.
"""

import time 
import math
import cv2
import numpy as np
from collections import defaultdict
from own_functions import ValueBufferTime, ValueBuffer
import settings as S

class GestureDetector():
    
    def __init__(self):
        self.hands_lm = [[],[]]
        self.pose_lm = []
        self.pose_visibilety = []
        self.pose_movement = []
        self.upper_body_len:int|None = None
        # grab gesture
        self.hand_status:list[int|None] = [None, None]           # 0 is closed, 1 is open, None is no hand
        self.hand_status_before:list[int|None] = [None, None]
        self.grab = [False, False]
        self.releas = [False, False]
        self.is_grabbing = [False, False]
        self.no_hand_counter = [0,0]

        ## control gestures
        self.pointing_up_start_time:int|None = None
        self.thumb_down_start_time:int|None = None
        self.give_the_finger_start_time:int|None = None
        self.arms_crossed_start_time:int|None = None
        self.covered_eyes_start_time:int|None = None
        self.info_gesture = False
        self.info_trigger = False
        self.termination_gesture = False
        self.visibilety_mode_gesture = False
        self.visibilety_mode_trigger = False
        self.clear_gesture = False
        self.clear_trigger = False
        self.swipe_course:list[dict] = []
        self.hand_to_hand_dist_course = ValueBufferTime(None)
        self.hand_shoulder_x_diff_max:int|None = None
        self.hand_shoulder_x_diff_max_time:int|None = None
        self.swiping_hand_id:int|None = None

    def clear_lm(self):
        self.hands_lm = [[],[]]
        self.pose_lm = []
    
    def find_info_trigger(self):
            self.info_trigger = False # reset trigger
            last_check = self.info_gesture # save results of the last check
            if self.find_info_gesture():
                if last_check == False:
                    # gusture triggered just now  
                    self.info_trigger = True
                    print('gesture detected: info_trigger')
            return self.info_trigger 

    def find_info_gesture(self)->bool:
        self.info_gesture = self.index_pointing_up()
        return self.info_gesture
    
    def index_pointing_up(self)->bool:
        for hand_lm in self.hands_lm:
            if not hand_lm:
                # this hand not found
                continue
            thumb_tip = hand_lm[4][1:3]
            index_tip = hand_lm[8][1:3]
            middle_tip = hand_lm[12][1:3]
            ring_tip = hand_lm[16][1:3]
            pinky_tip = hand_lm[20][1:3]
            index_mcp = hand_lm[5][1:3]
            # calculate
            index_dx = abs(index_mcp[0] - index_tip[0])
            index_dy = index_mcp[1] - index_tip[1]
            # decisions
            if index_dy > 2 * index_dx: 
                # index pointing upwards
                closer_to_thumb = True
                for tip in [middle_tip, ring_tip, pinky_tip]:
                    thump_dist = math.dist(thumb_tip, tip)
                    index_dist = math.dist(index_tip, tip)
                    if index_dist < 1.6 * thump_dist: 
                        closer_to_thumb = False
                        break

                if closer_to_thumb:
                    # thump colser to the rest of the fingers the index 
                    if not self.pointing_up_start_time:
                        self.pointing_up_start_time = time.time()
                        return False
                    if time.time() - self.pointing_up_start_time > 0.7: 
                        # hold this gesture 0.7 sec
                        return True
                    return False
        # all hand not in the correct position
        self.pointing_up_start_time = None
        return False

    def thumb_down(self)->bool:
        for hand_lm in self.hands_lm:
            if not hand_lm:
                # hand not found
                continue
            wrist  = hand_lm[0][1:3]
            thumb_tip = hand_lm[4][1:3]
            index_tip = hand_lm[8][1:3]
            middle_tip = hand_lm[12][1:3]
            ring_tip = hand_lm[16][1:3]
            pinky_tip = hand_lm[20][1:3]
            thumb_mcp = hand_lm[2][1:3]
            index_mcp = hand_lm[5][1:3]
            middle_mcp = hand_lm[9][1:3]
            ring_mcp = hand_lm[13][1:3]
            pinky_mcp = hand_lm[17][1:3]
            shoulder_lift = self.pose_lm[11][1:3]
            shoulder_right = self.pose_lm[12][1:3]
            # claculate
            thumb_dx = abs(thumb_mcp[0] - thumb_tip[0])
            thumb_dy = thumb_tip[1] - thumb_mcp[1]
            palm_dx = abs(index_mcp[0] - pinky_mcp[0])
            palm_dy = abs(index_mcp[1] - pinky_mcp[1])
            # decisions
            thumb_between_shoulders = False
            if shoulder_lift[0] < thumb_tip[0] < shoulder_right[0]:
                thumb_between_shoulders = True
            if shoulder_lift[0] > thumb_tip[0] > shoulder_right[0]:
                thumb_between_shoulders = True
            if thumb_between_shoulders:
                # x position of thumb is between the shoulders
                if palm_dy > palm_dx * 2:
                    # hand is thumb-side down
                    if thumb_dy > thumb_dx: 
                        # thumb pointing down (between 45° and 90°)
                        mcps_dist = 0
                        tips_dist = 0
                        for tip, mcp in [(index_tip, index_mcp),(middle_tip, middle_mcp),(ring_tip, ring_mcp),(pinky_tip, pinky_mcp)]:
                            tips_dist += math.dist(wrist, tip)
                            mcps_dist += math.dist(wrist, mcp)
                        finger_fist = tips_dist < mcps_dist
                        if finger_fist:
                            # finger tips colser to the wrist of the finger mcps
                            if not self.thumb_down_start_time:
                                self.thumb_down_start_time = time.time()
                                return False
                            if time.time() - self.thumb_down_start_time > 1: 
                                # hold this gesture 1 sec
                                return True
                            return False
        # all hands are not in the correct position
        self.thumb_down_start_time = None
        return False
    
    def give_the_finger(self)->bool:
        for hand_lm in self.hands_lm:
            if not hand_lm:
                # hand not found
                continue
            index_tip = hand_lm[8][1:3]
            middle_tip = hand_lm[12][1:3]
            ring_tip = hand_lm[16][1:3]
            pinky_tip = hand_lm[20][1:3]
            middle_mcp = hand_lm[9][1:3]
            middle_dy = middle_mcp[1] - middle_tip[1]
            # middle_dx = abs(middle_mcp[0] - middle_tip[0])
            # if middle_dy > 3 * middle_dx: 
            if middle_dy > 0: 
                # middle finger pointing more upwards
                closer_to_palm = True
                for tip in [index_tip, ring_tip, pinky_tip]:
                    mcp_dist = math.dist(middle_mcp, tip)
                    tip_dist = math.dist(middle_tip, tip)
                    if tip_dist < mcp_dist * 1.0: 
                        closer_to_palm = False
                        break

                if closer_to_palm:
                    # wrist colser to the rest of the fingers the middle finger 
                    if not self.give_the_finger_start_time:
                        self.give_the_finger_start_time = time.time()
                        return False
                    if time.time() - self.give_the_finger_start_time > 2: 
                        # hold this gesture 2 sec
                        return True
                    return False
        # all hands are not in the correct position
        self.give_the_finger_start_time = None
        return False

    def _(self):
        if self.give_the_finger():
            self.feel_slighted()

    def feel_slighted(self):
        self.termination_gesture = True
        print()
        print("     ╭─────────╮")
        print("    ╱           ╲")
        print("   │   ╭╮   ╭╮   │      ╭───────────────────────────────╮")
        print("   │   ╰╯   ╰╯   │      |   down't show me the finger!  |")
        print("   │      ╥      │   ╭──╯   I am out!                   |")
        print("   │    ╭───╮    │  ─╯  ╰───────────────────────────────╯")
        print("   │    ╰───╯    │")
        print("    ╲           ╱")
        print("     ╰─────────╯")
        print("       ╥     ╥")
        print("      ╥       ╥")
                
    def find_grab(self)-> bool|None:
        """ set and returns if the hand is grabbing or releasing now
            returns:
                True -> grab
                False -> releas
                None -> no action
        """
        grab = []
        for i in range(len(self.hand_status)):
            self.grab[i] = False
            self.releas[i] = False
            if self.hand_status_before[i] == 1 and self.hand_status[i] == 0:
                self.grab[i] = True
                self.is_grabbing[i] = True
                grab.append(True)
            elif self.is_grabbing[i] and self.hand_status[i] == 1:
                self.releas[i] = True
                self.is_grabbing[i] = False
                grab.append(True)
            else:
                grab.append(None)
            self.hand_status_before[i] = self.hand_status[i]
        return grab

    def find_termination_gesture(self)->bool:
        self.termination_gesture = self.arms_crossed_above_head() 
        self._()
        if self.termination_gesture:
            print('gesture detected: termination')
        return self.termination_gesture

    def arms_crossed_above_head(self)->bool:
        eye = self.pose_lm[1][1:3]
        hand_left = self.pose_lm[19][1:3]
        hand_right = self.pose_lm[20][1:3]
        elbow_left = self.pose_lm[13][1:3]
        elbow_right = self.pose_lm[14][1:3]
        forearm_len = math.dist(hand_left, elbow_left)
        if eye[1] > hand_left[1] and eye[1] > hand_right[1]:
            # hands ar over the head
            if hand_left[1] + forearm_len/3 < elbow_right[1]:
                if hand_right[1] + forearm_len/3 < elbow_left[1]:
                    # both hands above both elbows
                    x_direction_hands = hand_left[0] < hand_right[0]
                    x_direction_elbows = elbow_left[0] < elbow_right[0]
                    if x_direction_elbows != x_direction_hands:
                        # arms crossed
                        if not self.arms_crossed_start_time:
                            self.arms_crossed_start_time = time.time()
                            return False
                        if time.time() - self.arms_crossed_start_time > 2: 
                            # hold this gesture 2 sec
                            return True
                        return False
        # arms not in the correct position
        self.arms_crossed_start_time = None
        return False

    def hands_covering_eyes(self)->bool:
        hl=17; hr=18
        hand_left = self.pose_lm[hl][1:3]
        hand_right = self.pose_lm[hr][1:3]
        eye_left = self.pose_lm[3][1:3]
        eye_right = self.pose_lm[6][1:3]
        eyes_dist = math.dist(eye_left, eye_right)
        hand_eye_dist_left = math.dist(hand_left, eye_left)
        hand_eye_dist_right = math.dist(hand_right, eye_right)
        if hand_eye_dist_left < eyes_dist * 1.4 > hand_eye_dist_right:
            # hands are close to the eyes
            if self.pose_visibilety[hl][1] and self.pose_visibilety[hr][1]:
                # hands are visible
                # if not self.pose_movement[hl][1] and not self.pose_movement[hr][1]:
                #     # hands ar not moving
                    if not self.covered_eyes_start_time:
                        self.covered_eyes_start_time = time.time()
                        return False
                    if time.time() - self.covered_eyes_start_time > 0.5: 
                        # hold this gesture for 0.5 sec
                        return True
                    return False
        # arms not in the correct position
        self.covered_eyes_start_time = None
        return False

    def find_visibilety_mode_gesture(self):
        self.visibilety_mode_gesture = self.hands_covering_eyes()
        return self.visibilety_mode_gesture

    def find_visibilety_mode_trigger(self):
        self.visibilety_mode_trigger = False # reset trigger
        last_check = self.visibilety_mode_gesture # save results of the last check
        if self.find_visibilety_mode_gesture():
            if last_check == False:
                # gusture triggered just now  
                self.visibilety_mode_trigger = True
                print('gesture detected: visibilety_mode_trigger')
        return self.visibilety_mode_trigger          
    
    def double_arm_swipe(self)->bool:
        gesture_max_time = 0.7
        self.hand_to_hand_dist_course.buffering_time = gesture_max_time
        x_hand_l = self.pose_lm[15][1]
        x_hand_r = self.pose_lm[16][1]
        distance = x_hand_l - x_hand_r
        self.hand_to_hand_dist_course.add(distance)
        if self.hand_to_hand_dist_course.difference > self.upper_body_len * 2:
            # swipe distanze is large enough
            min_dist = self.hand_to_hand_dist_course.min
            max_dist = self.hand_to_hand_dist_course.max
            if min_dist < -self.upper_body_len * 0.7 and  max_dist > self.upper_body_len * 0.7:
                # arms are crossing during swiping
                return True
        # hand moves not fare or fast enough
        return False

    def find_clear_gesture(self)->bool:
        self.clear_gesture = self.thumb_down()
        return self.clear_gesture

    def find_clear_trigger(self)->bool:
        self.clear_trigger = False # reset trigger
        last_check = self.clear_gesture # save results of the last find gesture check
        if self.find_clear_gesture():
            if last_check == False:
                # gusture triggered just now  
                self.clear_trigger = True
                print('gesture detected: clear_trigger')
        return self.clear_trigger 

    # -----------------------------------------
    # detect grabbing methodes area
    # -----------------------------------------
    
    def hand_open_close_dynamic(self, hand_id, frame=None, draw=True, min_distance_difference=S.dynamic_grab_distance_difference, time_difference=S.dynamic_grab_time_difference):
        hand_lm = self.hands_lm[hand_id]
        wrist = hand_lm[0][1:3]
        middle_finger_tip = hand_lm[12][1:3]
        thumb_tip = hand_lm[4][1:3]
        pinky_tip = hand_lm[20][1:3]
        red = S.red
        blue = S.blue

        key = str(min_distance_difference)+str(time_difference)+str(hand_id)
        self.no_hand_counter[hand_id] = 0
        # get distance
        distance = max(math.dist(wrist, middle_finger_tip), math.dist(thumb_tip, pinky_tip))
        # buffering
        if getattr(self, "dist_smoother", None) is None:
            self.dist_smoother = defaultdict(lambda: ValueBuffer(3))
            self.dist_and_time_buffer = defaultdict(lambda: ValueBufferTime(time_difference))
            self.hand_status[hand_id] = 1 # initialisie with hand opening
        distance = self.dist_smoother[key].add_and_get_median(distance)
        self.dist_and_time_buffer[key].add(distance)

        # calcumation
        rel_dif = abs(self.dist_and_time_buffer[key].difference / self.dist_and_time_buffer[key].min)
        # desision
        if rel_dif >= min_distance_difference: # hand startus change
            if self.dist_and_time_buffer[key].i_max > self.dist_and_time_buffer[key].i_min: 
                # max follows min value
                self.hand_status[hand_id] = 1 # hand opening
            else:           
                # min follows max value
                self.hand_status[hand_id] = 0 # hand closing

        # drawing
        color = red
        if self.hand_status[hand_id]:
            color = blue
        if draw and frame is not None and S.draw_aperture:
            cv2.line(frame, wrist, middle_finger_tip, color, 3)
            cv2.line(frame, thumb_tip, pinky_tip, color, 3)
        return self.hand_status[hand_id]
    
    def no_hand_count(self,hand_id, frames_for_no_hand:int ,add=1):
        # set the hand status to None if a hand is not found during "frames_for_no_hand" Frames
        # will be reseted if a hand is found
        self.no_hand_counter[hand_id] += add
        if self.no_hand_counter[hand_id] >= frames_for_no_hand:
            self.hand_status[hand_id] = None
            return True
        return False 

    def hand_open_close_static(self,hand_id, frame, thr_open=S.hand_open_thrashold , thr_closed=S.hand_close_thrashold, buffer_size=S.hand_status_buffer_size, draw=False): 
        key = str(thr_open)+str(thr_closed)+str(hand_id)
        self.no_hand_counter[hand_id] = 0

        # create buffer
        if getattr(self, "status_smoother", None) is None:
            self.status_smoother = defaultdict(lambda: ValueBuffer(buffer_size))

        aperture, aperture_line = self.find_hand_aperture(hand_id)
        
        status = self.hand_status[hand_id] # stay like it is
        if aperture is not None:
            if aperture >= thr_open:
                status = 1 # open hand
            elif aperture <= thr_closed:
                status = 0 # closed hand

        if S.draw_aperture and draw:
            cv2.line(frame,*aperture_line, S.blue if status else S.red, 3)

        self.status_smoother[key].add(status)
        new_status = self.status_smoother[key].atleast(S.hand_status_buffer_atleast)
        if new_status is not None:
            self.hand_status[hand_id] = new_status
        return self.hand_status[hand_id]
        
    def find_hand_aperture(self,hand_id, aperture_range_len = [0.7, 1.7], aperture_range_width = [1.0, 1.7])->tuple[float,tuple]:
        '''
        Finds the normalized hand aperture as distance between the mean point of the hand tips and the mean wrist and thumb base point divided by the palm lenght.

        Parameters
        ----------
        frame: opencv image array
            contains frame to be processed
       
        show_aperture: bool
            If set to True, show the hand aperture with a line
        aperture_range: list of 2 floats containing the min aperture and max aperture to remap from 0 to 1

        default: [0.4, 1.7] gets remapped to [0, 1] 

        Returns
        --------
        frame, hand aperture (aperture)
        In case the aperture can't be computed, the value of aperture will be None
        '''
        aperture_len_norm = None
        aperture_wid_norm = None
        hand_lm = self.hands_lm[hand_id]
        # hand length
        wrist = hand_lm[0][1:3]
        middle_mcp = hand_lm[9][1:3]
        middle_tip = hand_lm[12][1:3]

        palm_len = math.dist(wrist, middle_mcp)
        hand_len = math.dist(wrist, middle_tip)

        if palm_len > 0:
            aperture_len = hand_len / palm_len
            aperture_len_norm = np.round(np.interp(aperture_len, aperture_range_len, [0, 100]), 1)

        # hand width
        pinky_mcp = hand_lm[17][1:3]
        index_mcp = hand_lm[5][1:3]
        thump_tip = np.array(hand_lm[4][1:3])
        pinky_tip = np.array(hand_lm[20][1:3])

        palm_width = math.dist(index_mcp, pinky_mcp)
        hand_width = math.dist(thump_tip, pinky_tip)
        
        if palm_width > 0:
            aperture_wid = hand_width / palm_width
            aperture_wid_norm = np.round(np.interp(aperture_wid, aperture_range_width, [0, 100]), 1)

        use_len = hand_len > hand_width * 1.2
        if use_len:
            return aperture_len_norm ,(wrist, middle_tip)
        return aperture_wid_norm ,(thump_tip, pinky_tip)
