#ifndef BHO_CHIP_H
#define BHO_CHIP_H
#include <stdint.h>

enum { BHO_OK = 0, BHO_BAD = 1, BHO_GAP = 2 };

int bho_load_definition(const uint8_t *buf, int len);   /* the panel, sent once */
int bho_receive(const uint8_t *packet, int len);         /* one update packet */
int bho_is_stale(void);                                  /* 1 = screen frozen, numbers greyed out */
int bho_wants_keyframe(void);                            /* 1 = please send a keyframe */
int bho_count(void);
int bho_shown(int widget, int *channel);                 /* testing: value a number widget shows */

#ifdef BHO_SECURE
void bho_set_key(const uint8_t master[32], uint8_t panel);  /* 256-bit key, loaded once at pairing */
uint32_t bho_rejected(void);                            /* packets dropped for a bad seal */
#endif

#endif
