// Shared behaviour for blog posts: footnotes, citation cards and
// table-of-contents highlighting.
// Load it at the end of <body>, after any script of the post's own.
(function() {
    'use strict';

    // Turn a footnote marker into a superscript number that links to the note
    // at the end of the post.
    function linkMarker(sup, n) {
        sup.id = 'fnref:' + n;

        var link = document.createElement('a');
        link.href = '#fn:' + n;
        link.className = 'footnote-ref';
        link.textContent = n;
        sup.appendChild(link);
    }

    // Copy the note into the margin beside its marker, then give the list item
    // its number and a link back to the marker.
    function linkItem(sup, li, n) {
        var sidenote = document.createElement('span');
        sidenote.className = 'sidenote';
        sidenote.setAttribute('role', 'note');
        sidenote.innerHTML = '<span class="sidenote-number">' + n + '</span>' + li.innerHTML;
        sup.after(sidenote);

        li.id = 'fn:' + n;
        var numSup = document.createElement('sup');
        numSup.textContent = n;
        var backLink = document.createElement('a');
        backLink.href = '#fnref:' + n;
        backLink.className = 'footnote-backref';
        backLink.textContent = '↩';

        var original = li.innerHTML;
        li.innerHTML = '';
        li.appendChild(numSup);
        li.insertAdjacentHTML('beforeend', ' ' + original + ' ');
        li.appendChild(backLink);
    }

    // Keyed footnotes: <sup data-fn="key"></sup> in the text and <li data-fn="key">
    // in the list. Numbers follow first appearance, and the list is reordered to match.
    function keyedFootnotes(footnotes) {
        var container = document.querySelector('.container');
        if (!container) return;

        var items = {};
        footnotes.querySelectorAll('li[data-fn]').forEach(function(li) {
            items[li.getAttribute('data-fn')] = li;
        });

        var counter = 0;
        var assigned = {};
        container.querySelectorAll('sup[data-fn]').forEach(function(sup) {
            var key = sup.getAttribute('data-fn');
            if (!key) return;

            if (!assigned[key]) {
                counter++;
                assigned[key] = counter;
            }
            var n = assigned[key];

            linkMarker(sup, n);
            var li = items[key];
            if (li && !li.id) linkItem(sup, li, n);
        });

        var ol = footnotes.querySelector('ol');
        Array.from(ol.querySelectorAll('li[id]')).sort(function(a, b) {
            return parseInt(a.id.replace('fn:', '')) - parseInt(b.id.replace('fn:', ''));
        }).forEach(function(li) { ol.appendChild(li); });
    }

    // Numbered footnotes: <sup>3</sup> in the text refers to the third list item.
    function numberedFootnotes(footnotes) {
        var body = document.querySelector('.post-body');
        if (!body) return;

        var items = footnotes.querySelectorAll('li');
        body.querySelectorAll('sup').forEach(function(sup) {
            var n = sup.textContent.trim();
            if (!/^\d+$/.test(n)) return;

            sup.textContent = '';
            linkMarker(sup, n);
            var li = items[parseInt(n) - 1];
            if (li) linkItem(sup, li, n);
        });
    }

    document.addEventListener('DOMContentLoaded', function() {
        var footnotes = document.querySelector('.footnotes');
        if (!footnotes) return;

        if (footnotes.querySelector('li[data-fn]')) keyedFootnotes(footnotes);
        else numberedFootnotes(footnotes);
    });

    // Citations: <span class="citation">[<a href="#ref-3">3</a>, ...]</span>. Hovering
    // or focusing one shows the reference-list entries it points to in a card.
    var card = null;
    var cardOwner = null;
    var hideTimer = null;

    function hideCard() {
        if (card) card.remove();
        card = cardOwner = null;
    }

    function showCard(citation) {
        clearTimeout(hideTimer);
        if (cardOwner === citation) return;
        hideCard();

        var entries = [];
        citation.querySelectorAll('a[href^="#"]').forEach(function(link) {
            var entry = document.getElementById(link.getAttribute('href').slice(1));
            if (entry) entries.push([link.textContent, entry.innerHTML]);
        });
        if (!entries.length) return;

        card = document.createElement('div');
        card.className = 'citation-card';
        card.setAttribute('role', 'tooltip');
        card.innerHTML = entries.map(function(entry) {
            return '<div class="citation-card-entry"><span class="citation-card-number">[' +
                entry[0] + ']</span><span>' + entry[1] + '</span></div>';
        }).join('');
        card.addEventListener('mouseenter', function() { clearTimeout(hideTimer); });
        card.addEventListener('mouseleave', scheduleHide);
        document.body.appendChild(card);
        cardOwner = citation;

        // Centre the card under the citation, kept inside the window; put it
        // above the citation when there is no room below.
        var anchor = citation.getBoundingClientRect();
        var width = card.offsetWidth;
        var height = card.offsetHeight;
        var viewport = document.documentElement.clientWidth;
        var left = anchor.left + anchor.width / 2 - width / 2;
        left = Math.max(16, Math.min(left, viewport - width - 16));
        var top = anchor.bottom + 6;
        if (top + height > window.innerHeight && anchor.top - height - 6 > 0) {
            top = anchor.top - height - 6;
        }
        card.style.left = left + window.scrollX + 'px';
        card.style.top = top + window.scrollY + 'px';
    }

    function scheduleHide() {
        clearTimeout(hideTimer);
        hideTimer = setTimeout(hideCard, 150);
    }

    function citationOf(event) {
        return event.target.closest ? event.target.closest('.citation') : null;
    }

    document.addEventListener('mouseover', function(event) {
        var citation = citationOf(event);
        if (citation) showCard(citation);
    });
    document.addEventListener('mouseout', function(event) {
        if (citationOf(event)) scheduleHide();
    });
    document.addEventListener('focusin', function(event) {
        var citation = citationOf(event);
        if (citation) showCard(citation);
    });
    document.addEventListener('focusout', function(event) {
        if (citationOf(event)) scheduleHide();
    });
    document.addEventListener('keydown', function(event) {
        if (event.key === 'Escape') hideCard();
    });

    // Table of contents: mark the link of the section being read. A section counts
    // as reached once its top is within `offset` pixels of the top of the viewport.
    // Two attributes on .toc-sidebar adjust this per post:
    //   data-toc-offset="200"      the offset in pixels (default 120)
    //   data-toc-default="first"   keep the first link marked above the first section
    var toc = document.querySelector('.toc-sidebar');
    if (!toc) return;

    var links = Array.from(toc.querySelectorAll('a'));
    var sections = links.map(function(a) {
        return document.querySelector(a.getAttribute('href'));
    });
    var offset = Number(toc.dataset.tocOffset || 120);
    var fallback = toc.dataset.tocDefault === 'first' ? 0 : null;

    function updateToc() {
        var active = fallback;
        sections.forEach(function(section, i) {
            if (section && section.getBoundingClientRect().top <= offset) active = i;
        });
        links.forEach(function(link, i) {
            link.classList.toggle('active', i === active);
        });
    }

    window.addEventListener('scroll', updateToc, { passive: true });
    updateToc();
})();
