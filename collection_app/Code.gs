/**
 * Grain photo collector (Google Apps Script web app).
 * Photos taken in a phone browser are saved straight into YOUR Google Drive, in
 *   beans_project/wild_photos/<session>/<type>/<single|many>/ ,  .../mixed/<counts>/ ,  .../<extra>/
 * and every upload is logged in the spreadsheet beans_project/wild_photos/collection_log.
 *
 * ONE-TIME SETUP
 *   1. Set ACCESS_CODE below to a code you will give your helpers.
 *   2. Run the function `setup` once (Run button). Approve the permissions (Drive, Sheets, send email).
 *   3. Deploy > New deployment > type "Web app": Execute as "Me", Who has access "Anyone". Copy the URL.
 * After changing ACCESS_CODE later, run `setup` again (no need to redeploy).
 */

const ACCESS_CODE = 'CHANGE-ME';             // <-- your access code; after changing it, run setup() again
// Who may get the code by email ("Forgot the code?" on the first screen). Add helpers' addresses, then run setup()
// again. A request from any other address is ignored (the page gives the same reply either way).
const ALLOWED_EMAILS = ['you@example.com'];
const PROJECT_FOLDER = 'beans_project';         // existing folder in My Drive (created if missing)
const PHOTOS_FOLDER = 'wild_photos';

const TYPES = ['black_chickpeas', 'chickpeas', 'matki', 'moong', 'rajma'];
const KINDS = ['single', 'many'];
const EXTRAS = ['other', 'distance_series', 'imperfect', 'hard'];
const MAX_BYTES = 25 * 1024 * 1024;
const APP_URL = 'PASTE-YOUR-WEB-APP-URL-HERE';
const UPLOAD_HEADERS = ['uploaded_at', 'session', 'collector', 'place', 'light', 'type', 'kind', 'mixture', 'extra',
  'original_name', 'saved_as', 'file_id', 'bytes', 'mime', 'folder_path', 'width_px', 'height_px', 'megapixels'];

// ------------------------------------------------------------------ setup / web entry
function setup() {
  const props = PropertiesService.getScriptProperties();
  const proj = findOrCreateFolder_(DriveApp.getRootFolder(), PROJECT_FOLDER);
  const photos = findOrCreateFolder_(proj, PHOTOS_FOLDER);
  let logId = props.getProperty('LOG_ID');
  let ss = null;
  if (logId) { try { ss = SpreadsheetApp.openById(logId); } catch (e) { ss = null; } }
  if (!ss) {
    ss = SpreadsheetApp.create('collection_log');
    DriveApp.getFileById(ss.getId()).moveTo(photos);
    const up = ss.getSheets()[0]; up.setName('uploads');
    up.appendRow(UPLOAD_HEADERS);
    up.setFrozenRows(1);
    const se = ss.insertSheet('sessions');
    se.appendRow(['started_at', 'session', 'collector', 'place', 'light', 'phone_note', 'type_order', 'note']);
    se.setFrozenRows(1);
  }
  props.setProperties({ ACCESS_CODE: String(ACCESS_CODE), PHOTOS_ID: photos.getId(), LOG_ID: ss.getId(),
                        ALLOWED_EMAILS: JSON.stringify(ALLOWED_EMAILS.map(e => String(e).trim().toLowerCase())) });
  Logger.log('Ready. Photos folder: ' + photos.getUrl() + '  Log: ' + ss.getUrl());
}

function doGet() {
  return HtmlService.createHtmlOutputFromFile('Index')
    .setTitle('Grain photo collector')
    .addMetaTag('viewport', 'width=device-width, initial-scale=1, maximum-scale=1');
}

// ------------------------------------------------------------------ called from the page
function checkCode(code) {
  return code === PropertiesService.getScriptProperties().getProperty('ACCESS_CODE');
}

/** "Forgot the code?": emails link + code, only to an address on ALLOWED_EMAILS, at most once per 10 minutes each. */
function emailCode(email) {
  const e = String(email || '').trim().toLowerCase();
  const reply = 'If this address is on the organiser\'s list, the code is on its way. Check your inbox and spam folder.';
  if (!/^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(e)) return reply;
  const props = PropertiesService.getScriptProperties();
  const allowed = JSON.parse(props.getProperty('ALLOWED_EMAILS') || '[]');
  if (allowed.indexOf(e) < 0) return reply;
  const cache = CacheService.getScriptCache();
  if (cache.get('mail:' + e)) return reply;
  cache.put('mail:' + e, '1', 600);
  MailApp.sendEmail({
    to: e,
    subject: 'Grain photo collector: your access code',
    body: 'Access code: ' + props.getProperty('ACCESS_CODE') + '\n\nOpen the collector in Chrome on your phone: ' + APP_URL +
          '\n\nYou got this email because someone asked for the code for this address in the Grain photo collector.'
  });
  return reply;
}

/** Link + code for inviting a helper (only after the code was entered correctly). */
function getShareInfo(code) {
  auth_(code);
  return { url: APP_URL, code: code };
}

function startSession(code, info) {
  auth_(code);
  const collector = clean_(info.collector, 20), place = clean_(info.place, 30), light = clean_(info.light, 30);
  if (!collector || !place || !light) throw new Error('Please fill in nickname, place and light.');
  const tz = Session.getScriptTimeZone();
  const stamp = Utilities.formatDate(new Date(), tz, 'yyyyMMdd_HHmm');
  const session = [stamp, collector, place, light].join('_').toLowerCase();
  const order = shuffle_(TYPES.slice());
  sheet_('sessions').appendRow([new Date(), session, collector, place, light, clean_(info.phone, 40), order.join(' '), clean_(info.note, 200)]);
  return { session: session, order: order };
}

/**
 * meta = {session, collector, place, light, type, kind, mixture, extra, name, mime}
 * b64 = the original photo file as base64 (unchanged bytes, so date / phone details are kept).
 */
function uploadPhoto(code, meta, b64) {
  auth_(code);
  const session = clean_(meta.session, 80);
  if (!/^\d{8}_\d{4}_/.test(session)) throw new Error('Unknown session. Start a session first.');
  let parts = [session];
  if (meta.extra) {
    if (EXTRAS.indexOf(meta.extra) < 0) throw new Error('Unknown extra folder.');
    parts.push(meta.extra);
  } else if (meta.mixture) {
    const mix = clean_(meta.mixture, 80);
    if (!/^([a-z_]+\d+)(_[a-z_]+\d+)+$/.test(mix)) throw new Error('Mixture needs at least two types with counts.');
    parts.push('mixed', mix);
  } else {
    if (TYPES.indexOf(meta.type) < 0 || KINDS.indexOf(meta.kind) < 0) throw new Error('Unknown type or kind.');
    parts.push(meta.type, meta.kind);
  }
  const bytes = Utilities.base64Decode(b64);
  if (bytes.length > MAX_BYTES) throw new Error('Photo too large.');
  const mime = /^image\/(jpeg|png|heic|heif|webp)$/.test(meta.mime) ? meta.mime : 'image/jpeg';
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);
  let folder;
  try { folder = folderPath_(parts); } finally { lock.releaseLock(); }
  const ext = (String(meta.name || '').match(/\.(jpe?g|png|heic|heif|webp)$/i) || ['.jpg'])[0].toLowerCase();
  const tz = Session.getScriptTimeZone();
  const savedAs = Utilities.formatDate(new Date(), tz, 'yyyyMMdd_HHmmss') + '_' +
                  Math.random().toString(36).slice(2, 6) + ext;
  const file = folder.createFile(Utilities.newBlob(bytes, mime, savedAs));
  const w = Math.max(0, parseInt(meta.width, 10) || 0), h = Math.max(0, parseInt(meta.height, 10) || 0);
  const up = sheet_('uploads');
  ensureHeaders_(up);
  up.appendRow([new Date(), session, clean_(meta.collector, 20), clean_(meta.place, 30), clean_(meta.light, 30),
    meta.type || '', meta.kind || '', meta.mixture || '', meta.extra || '', String(meta.name || '').replace(/[^\w.\-]/g, '').slice(0, 120), savedAs,
    file.getId(), bytes.length, mime, parts.join('/'), w || '', h || '', w && h ? Math.round(w * h / 1e5) / 10 : '']);
  return { ok: true, saved: savedAs, path: parts.join('/') };
}

// ------------------------------------------------------------------ helpers
function auth_(code) {
  if (!checkCode(code)) throw new Error('Wrong access code.');
}

function clean_(s, n) {
  return String(s || '').toLowerCase().replace(/[^a-z0-9_\- ]/g, '').trim().replace(/[\s\-]+/g, '-').slice(0, n);
}

function ensureHeaders_(sh) {
  if (sh.getLastColumn() < UPLOAD_HEADERS.length) sh.getRange(1, 1, 1, UPLOAD_HEADERS.length).setValues([UPLOAD_HEADERS]);
}

function sheet_(name) {
  return SpreadsheetApp.openById(PropertiesService.getScriptProperties().getProperty('LOG_ID')).getSheetByName(name);
}

function findOrCreateFolder_(parent, name) {
  const it = parent.getFoldersByName(name);
  return it.hasNext() ? it.next() : parent.createFolder(name);
}

function folderPath_(parts) {
  const cache = CacheService.getScriptCache();
  const key = 'f:' + parts.join('/');
  const hit = cache.get(key);
  if (hit) { try { return DriveApp.getFolderById(hit); } catch (e) { /* folder removed: rebuild */ } }
  let f = DriveApp.getFolderById(PropertiesService.getScriptProperties().getProperty('PHOTOS_ID'));
  parts.forEach(p => { f = findOrCreateFolder_(f, p); });
  cache.put(key, f.getId(), 21600);
  return f;
}

function shuffle_(a) {
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}
