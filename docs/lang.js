// Language switch shared by every page: 中文 / EN / 对照 (both, the default).
// Markup: any element with class "zh" or "en"; html[data-lang] decides which are shown (see style.css).
// Pages that build text in JavaScript use T(zh, en) for HTML and S(zh, en) for SVG labels,
// and redraw on the "langchange" event. A ?lang=zh|en|both query parameter overrides the saved choice.
(function () {
  var KEY = 'tpu-lab-lang', root = document.documentElement, saved = null;
  var ok = function (l) { return l === 'zh' || l === 'en' || l === 'both'; };
  var asked = (location.search.match(/[?&]lang=(zh|en|both)\b/) || [])[1];   // ?lang=en makes a shareable link
  try { saved = localStorage.getItem(KEY); } catch (e) {}
  var lang = asked || (ok(saved) ? saved : 'both');
  root.setAttribute('data-lang', lang);

  window.T = function (zh, en) {
    return '<span class="zh">' + zh + '</span><span class="en" lang="en">' + en + '</span>';
  };
  window.S = function (zh, en) {
    var l = root.getAttribute('data-lang');
    return l === 'zh' ? zh : l === 'en' ? en : zh + ' · ' + en;
  };

  function set(l) {
    root.setAttribute('data-lang', l);
    root.lang = l === 'en' ? 'en' : 'zh';
    try { localStorage.setItem(KEY, l); } catch (e) {}
    var bs = document.querySelectorAll('.langs button');
    for (var i = 0; i < bs.length; i++) bs[i].setAttribute('aria-pressed', String(bs[i].getAttribute('data-l') === l));
    window.dispatchEvent(new Event('langchange'));
  }

  document.addEventListener('DOMContentLoaded', function () {
    var nav = document.querySelector('nav');
    if (nav) {
      var box = document.createElement('span');
      box.className = 'langs';
      box.setAttribute('role', 'group');
      box.setAttribute('aria-label', '语言 / Language');
      [['zh', '中文'], ['en', 'EN'], ['both', '对照']].forEach(function (p) {
        var b = document.createElement('button');
        b.type = 'button';
        b.setAttribute('data-l', p[0]);
        b.textContent = p[1];
        b.addEventListener('click', function () { set(p[0]); });
        box.appendChild(b);
      });
      nav.appendChild(box);
    }
    set(root.getAttribute('data-lang'));
  });
})();
