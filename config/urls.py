from django.contrib import admin
from django.urls import path
from analysis import views

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', views.dashboard, name='dashboard'),
    path('eeg-analysis/', views.eeg_analysis, name='eeg_analysis'),
    path('mindfulness/', views.mindfulness_analysis, name='mindfulness'),
    path('neurological/', views.neurological_screening, name='neurological'),
    path('resting-results/', views.resting_results, name='resting_results'),
]