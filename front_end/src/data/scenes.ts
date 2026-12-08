import type { GuidanceResult, Language } from '../types'

export const scenes = [
  {
    id: 'city',
    title: 'The everyday journey',
    label: 'City crossing',
    image: '/images/showcase-street.webp',
    zh: '左前方有行人，请先确认右侧路况，再谨慎向右绕行。',
    en: 'A pedestrian is ahead on your left. Check the right side before going around.',
    detections: [
      {
        id: 1,
        label: 'person',
        zone: 'left Near',
        x1y1x2y2: [220, 210, 385, 600],
      },
      {
        id: 2,
        label: 'car',
        zone: 'right Far',
        x1y1x2y2: [660, 250, 890, 420],
      },
    ],
  },
  {
    id: 'room',
    title: 'A familiar space, reimagined',
    label: 'Indoor awareness',
    image: '/images/showcase-room.webp',
    zh: '前方有椅子和桌子，请先停下，确认周围路况后再选择绕行方向。',
    en: 'A chair and table are ahead. Stop and check your surroundings before choosing a way around.',
    detections: [
      {
        id: 1,
        label: 'chair',
        zone: 'left Near',
        x1y1x2y2: [110, 300, 390, 620],
      },
      {
        id: 2,
        label: 'dining table',
        zone: 'right Near',
        x1y1x2y2: [440, 350, 820, 620],
      },
    ],
  },
  {
    id: 'walkway',
    title: 'A moment of clarity',
    label: 'Open walkway',
    image: '/images/showcase-walkway.webp',
    zh: '前方未检测到障碍物，请先确认路况，再谨慎直行。',
    en: 'No obstacles detected ahead. Check the path first, then proceed straight cautiously.',
    detections: [],
  },
]

export function showcaseResult(
  index: number,
  language: Language,
): GuidanceResult {
  const scene = scenes[index % scenes.length]
  return {
    audio: null,
    text_command: language === 'ZH' ? scene.zh : scene.en,
    imp_image_info: scene.detections.filter((item) =>
      item.zone.includes('Near'),
    ),
    other_image_info: scene.detections.filter((item) =>
      item.zone.includes('Far'),
    ),
    resized_image: null,
    mode_selection: 'detection',
  }
}
