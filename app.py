import os
import base64
import io
import sqlite3
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

import cv2
import face_recognition as fr
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps

THRESHOLD = 0.50
LOCAL = os.getenv('ATTENDANCE_LOCAL') == '1'
COLUMNS = ['Name', 'Date', 'Time']


def now():
    return datetime.now(ZoneInfo('Asia/Kolkata'))


# Database: keep existing local records; online records stay in the session.
def open_database():
    path = ':memory:'
    if LOCAL:
        folder = Path(__file__).parent / 'private_data'
        folder.mkdir(exist_ok=True)
        path = str(folder / 'attendance.sqlite3')
    db = sqlite3.connect(path, check_same_thread=False)
    db.execute('CREATE TABLE IF NOT EXISTS faces(name TEXT PRIMARY KEY, vector BLOB)')
    db.execute('CREATE TABLE IF NOT EXISTS attendance(name TEXT, day TEXT, stamp TEXT, PRIMARY KEY(name,day))')
    db.commit()
    return db


def load_faces():
    faces = {}
    for name, vector in db.execute('SELECT name, vector FROM faces'):
        faces[name] = np.frombuffer(vector, dtype=np.float64).copy()
    return faces


def register_face(name, vector):
    db.execute('INSERT OR REPLACE INTO faces VALUES (?, ?)', (name, vector.astype(np.float64).tobytes()))
    db.commit()


def remove_face(name):
    db.execute('DELETE FROM faces WHERE name=?', (name,))
    db.commit()


def mark_attendance(name):
    date = now().strftime('%Y-%m-%d')
    time = now().strftime('%H:%M:%S')
    # The database prevents duplicate attendance on the same day.
    result = db.execute('INSERT OR IGNORE INTO attendance VALUES (?, ?, ?)', (name, date, time))
    db.commit()
    fresh = result.rowcount == 1
    time = db.execute('SELECT stamp FROM attendance WHERE name=? AND day=?', (name, date)).fetchone()[0]
    return fresh, time


def attendance_records():
    return pd.read_sql_query('SELECT name AS Name, day AS Date, stamp AS Time FROM attendance ORDER BY day DESC, stamp DESC', db)


# Convert uploaded photos to RGB arrays.
def read_image(file):
    image = ImageOps.exif_transpose(Image.open(file)).convert('RGB')
    image.thumbnail((1200, 1200))
    return np.ascontiguousarray(np.array(image, dtype=np.uint8))


# Face recognition: the same steps as the original notebook.
def match(rgb, faces, scale=1.0):
    img = cv2.resize(rgb, None, fx=scale, fy=scale)
    img = np.ascontiguousarray(img, dtype=np.uint8)
    face_loc = fr.face_locations(img, number_of_times_to_upsample=0 if scale < 1 else 1)
    face_enc = fr.face_encodings(img, face_loc)
    classnames = list(faces.keys())
    encodelist_knownfaces = list(faces.values())
    results = []

    for enc_data, loc in zip(face_enc, face_loc):
        name = None
        if len(encodelist_knownfaces) > 0:
            distance = fr.face_distance(encodelist_knownfaces, enc_data)
            index = np.argmin(distance)
            if distance[index] < THRESHOLD:
                name = classnames[index]
        top, right, bottom, left = loc
        box = (int(top/scale), int(right/scale), int(bottom/scale), int(left/scale))
        results.append((name, box))
    return results


def overlay(rgb, results, statuses):
    out=rgb.copy()
    for name,(top,right,bottom,left) in results:
        color=(70,230,160) if name else (255,90,90)
        cv2.rectangle(out,(left,top),(right,bottom),color,2)
        cv2.putText(out,name or 'Unknown',(max(0,left),max(22,top-8)),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
        if name in statuses:
            status,stamp=statuses[name]
            cv2.putText(out,status,(max(0,left),min(out.shape[0]-10,bottom+22)),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1)
    if statuses:
        name,(status,stamp)=next(reversed(statuses.items()))
        h,w=out.shape[:2]; cv2.rectangle(out,(0,h-65),(w,h),(15,35,30),-1)
        cv2.putText(out,f'{name}: {status}',(10,h-38),cv2.FONT_HERSHEY_SIMPLEX,.55,(100,255,180),2)
        cv2.putText(out,f'{stamp} | You may leave now.',(10,h-13),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
    return out

st.set_page_config(page_title='Face Attendance Studio',page_icon='📷',layout='wide')
st.markdown('''<style>.block-container{max-width:1100px;padding-top:2rem} h1{letter-spacing:-1.5px} [data-testid="stMetric"]{background:#172332;padding:18px;border-radius:12px}</style>''',unsafe_allow_html=True)
st.caption('COMPUTER VISION / ATTENDANCE')
st.title('Face Attendance Studio')
st.write('Recognize registered faces and record attendance once per day.')
if 'db' not in st.session_state:
    st.session_state.db = open_database()
db = st.session_state.db
faces = load_faces()
page=st.sidebar.radio('Navigate',['Dashboard','Register faces','Live recognition','Attendance records'])
st.sidebar.caption('Match threshold: 0.50 · India time')
st.sidebar.info('Use consenting participants only. No liveness verification. '+('Local records are stored on this computer.' if LOCAL else 'Online demo: data is session-only; export before closing.'))
if page != 'Live recognition':
    st.session_state.pop('browser_state', None)

if page=='Register faces':
    st.subheader('Register a person')
    name=st.text_input('Name',max_chars=60).strip()
    source=st.radio('Photo source',['Upload','Take photo'],horizontal=True)
    photo=st.file_uploader('Upload one clear face',type=['jpg','jpeg','png']) if source=='Upload' else st.camera_input('Capture face')
    consent=st.checkbox('I have permission to use this photo for recognition.')
    if st.button('Register',type='primary'):
        if not name or photo is None or not consent: st.warning('Enter a name, provide a photo and confirm permission.')
        else:
            try:
                rgb = read_image(photo)
                vectors = fr.face_encodings(rgb)
                if len(vectors)!=1: st.warning('Provide exactly one detectable face.')
                else:
                    register_face(name, vectors[0])
                    st.success(f'{name} registered.')
                    faces = load_faces()
            except Exception as e: st.error(str(e))
    st.write('Registered people:',', '.join(faces) or 'None')
    if faces:
        selected=st.selectbox('Remove registration',list(faces))
        if st.button('Remove'):
            remove_face(selected)
            st.rerun()
elif page=='Live recognition':
    st.subheader('Recognition camera')
    if not faces: st.warning('Register at least one face first.')
    else:
        mode = st.radio('Input', ['Browser webcam', 'Take photo', 'Upload'], horizontal=True)
        if mode=='Browser webcam':
            st.caption('Start the camera and allow browser permission. Voice plays on your device.')
            camera_component = components.declare_component('browser_camera', path=str(Path(__file__).parent / 'browser_camera'))
            state = st.session_state.setdefault('browser_state', {'reply': None, 'seen': set(), 'active': {}})
            packet = camera_component(reply=state['reply'], key='browser_camera', default=None)
            if isinstance(packet, dict) and packet.get('id') and (not state['reply'] or packet['id'] != state['reply']['id']):
                reply = {'id': packet['id'], 'boxes': [], 'speech': [], 'message': ''}
                try:
                    raw = base64.b64decode(packet['image'].split(',',1)[1], validate=True)
                    if len(raw)>500000: raise ValueError('Frame too large')
                    rgb = read_image(io.BytesIO(raw))
                    h,w = rgb.shape[:2]
                    results = match(rgb, faces, .75)
                    visible = {n for n,_ in results if n}
                    for old_name in list(state['active']):
                        if old_name not in visible:
                            del state['active'][old_name]
                    for name,(top,right,bottom,left) in results:
                        status = 'Unknown'
                        stamp = ''
                        if name:
                            if name not in state['active']:
                                fresh,stamp = mark_attendance(name)
                                status = 'Attendance Marked' if fresh else 'Already Marked Today'
                                state['active'][name] = (status,stamp)
                                token = (name, now().strftime('%Y-%m-%d'))
                                if token not in state['seen']:
                                    reply['speech'].append(f'Hello {name}. Your attendance has been marked successfully. Thank you. You may leave now.' if fresh else f'{name}, your attendance has already been marked today.')
                                    state['seen'].add(token)
                            status,stamp = state['active'][name]
                            reply['message'] = f'{name}: {status} | {stamp} | You may leave now.'
                        reply['boxes'].append({'name':name or 'Unknown','status':status,'known':bool(name),'box':[left/w,top/h,right/w,bottom/h]})
                except Exception as e:
                    reply['message'] = str(e)
                state['reply'] = reply
                st.rerun()
        else:
            st.session_state.pop('browser_state', None)
            photo=st.camera_input('Capture') if mode=='Take photo' else st.file_uploader('Choose photo',type=['jpg','jpeg','png'])
            if photo is not None and st.button('Recognize and mark attendance'):
                try:
                    rgb = read_image(photo)
                    results = match(rgb, faces)
                    statuses = {}
                    for name,_ in results:
                        if name and name not in statuses:
                            fresh, stamp = mark_attendance(name)
                            status = 'Attendance Marked' if fresh else 'Already Marked Today'
                            statuses[name] = (status, stamp)
                    st.image(overlay(rgb,results,statuses),use_container_width=True)
                    if not statuses: st.warning('No registered face matched.')
                    for name,(status,stamp) in statuses.items(): st.success(f'{name}: {status} at {stamp}')
                except Exception as e: st.error(str(e))
        st.dataframe(attendance_records(), hide_index=True, use_container_width=True)
else:
    df = attendance_records()
    today = df[df.Date == now().strftime('%Y-%m-%d')]
    if page=='Dashboard':
        a, b, c = st.columns(3)
        a.metric('Registered people', len(faces))
        b.metric('Today’s attendance', len(today))
        c.metric('Total records', len(df))
        st.subheader('Today’s attendance')
        st.dataframe(today, hide_index=True, use_container_width=True)
        if not df.empty: st.bar_chart(df.groupby('Date').size())
    else:
        st.subheader('Attendance records')
        st.dataframe(df, hide_index=True, use_container_width=True)
    st.download_button('Download attendance CSV',df.to_csv(index=False),'attendence.csv','text/csv')
st.caption('Built by Aldrin Jaison · Python / OpenCV / face_recognition / Streamlit')
