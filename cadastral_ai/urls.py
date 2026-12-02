"""
URL configuration for cadastral_ai project.
"""

from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.http import HttpResponse
from django.urls import include, path, re_path
from django.views.static import serve

FAVICON_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'>"
    "<rect width='32' height='32' rx='8' fill='#111827'/>"
    "<g transform='translate(6,6) scale(0.833)' fill='none' stroke='#ffffff' "
    "stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'>"
    "<polygon points='3 6 9 3 15 6 21 3 21 18 15 21 9 18 3 21'/>"
    "<line x1='9' y1='3' x2='9' y2='18'/>"
    "<line x1='15' y1='6' x2='15' y2='21'/>"
    "</g></svg>"
)


def favicon_view(request):
    return HttpResponse(FAVICON_SVG, content_type="image/svg+xml")


urlpatterns = [
    path("favicon.ico", favicon_view, name="favicon"),
    path("admin/", admin.site.urls),
    path("", include("mapper.urls")),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATIC_ROOT)
else:
    # Serve uploaded drone orthophotos/previews on single-instance deployments
    urlpatterns += [
        re_path(r"^media/(?P<path>.*)$", serve, {"document_root": settings.MEDIA_ROOT}),
    ]
