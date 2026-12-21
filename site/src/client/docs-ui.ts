function initDrawer(): void {
  const menuBtn = document.getElementById('mobile-menu-btn');
  const backdrop = document.getElementById('sidebar-backdrop');
  if (!menuBtn || !backdrop) return;

  const setOpen = (open: boolean) => {
    document.body.classList.toggle('drawer-open', open);
    menuBtn.setAttribute('aria-expanded', open ? 'true' : 'false');
  };

  menuBtn.addEventListener('click', () => {
    setOpen(!document.body.classList.contains('drawer-open'));
  });
  backdrop.addEventListener('click', () => setOpen(false));
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && document.body.classList.contains('drawer-open')) {
      setOpen(false);
    }
  });
}

function initTocSpy(): void {
  const tocLinks = Array.from(document.querySelectorAll('.toc-link')) as HTMLAnchorElement[];
  if (tocLinks.length === 0) return;

  const pairs = tocLinks
    .map((link) => {
      const id = decodeURIComponent(link.getAttribute('href')?.slice(1) ?? '');
      const heading = id ? document.getElementById(id) : null;
      return heading ? { link, heading } : null;
    })
    .filter((p): p is { link: HTMLAnchorElement; heading: HTMLElement } => Boolean(p));

  if (pairs.length === 0) return;

  const setActive = (target: HTMLAnchorElement) => {
    tocLinks.forEach((l) => l.classList.toggle('active', l === target));
  };

  setActive(pairs[0].link);

  const observer = new IntersectionObserver(
    (entries) => {
      const visible = entries
        .filter((e) => e.isIntersecting)
        .sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
      if (visible.length > 0) {
        const match = pairs.find((p) => p.heading === visible[0].target);
        if (match) setActive(match.link);
      }
    },
    { rootMargin: '-76px 0px -70% 0px', threshold: 0 },
  );

  pairs.forEach((p) => observer.observe(p.heading));
}

function scrollActiveSidebarLink(): void {
  const active = document.querySelector('.sidebar-link[aria-current="page"]') as HTMLElement | null;
  if (!active) return;
  active.scrollIntoView({ block: 'center', behavior: 'instant' as ScrollBehavior });
}

initDrawer();
initTocSpy();
scrollActiveSidebarLink();
