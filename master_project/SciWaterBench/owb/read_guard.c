#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <limits.h>
static int permitted(const char *path){
  if(!path)return 0;
  char resolved[PATH_MAX],abs[PATH_MAX];
  if(!realpath(path,resolved)){
    if(path[0]=='/')snprintf(resolved,sizeof(resolved),"%s",path);
    else {if(!getcwd(abs,sizeof(abs)))return 0;snprintf(resolved,sizeof(resolved),"%s/%s",abs,path);}
  }
  const char *all=getenv("OWB_READ_FILES");
  if(all){char *copy=strdup(all),*save=NULL;for(char *p=strtok_r(copy,":",&save);p;p=strtok_r(NULL,":",&save)){
    if(!strcmp(resolved,p)){free(copy);return 1;}}
    free(copy);}
  all=getenv("OWB_READ_DIRS");
  if(all){char *copy=strdup(all),*save=NULL;for(char *p=strtok_r(copy,":",&save);p;p=strtok_r(NULL,":",&save)){
    size_t n=strlen(p);if(!strncmp(resolved,p,n)&&(resolved[n]=='/'||resolved[n]==0)){free(copy);return 1;}}
    free(copy);}
  const char *prefix="OWB_DENIED ";write(2,prefix,strlen(prefix));write(2,resolved,strlen(resolved));write(2,"\n",1);
  errno=EACCES;return 0;
}
#define OPEN_FN(name) int name(const char *p,int flags,...){static int(*real)(const char*,int,...)=NULL;if(!real)real=dlsym(RTLD_NEXT,#name); mode_t mode=0;if(flags&O_CREAT){va_list ap;va_start(ap,flags);mode=va_arg(ap,int);va_end(ap);}if((flags&(O_WRONLY|O_RDWR|O_CREAT|O_TRUNC))||!permitted(p)){errno=EACCES;return -1;}return real(p,flags,mode);}
OPEN_FN(open)
OPEN_FN(open64)
#define FOPEN_FN(name) FILE *name(const char*p,const char*m){static FILE*(*real)(const char*,const char*)=NULL;if(!real)real=dlsym(RTLD_NEXT,#name);if(strpbrk(m,"wa+")||!permitted(p)){errno=EACCES;return NULL;}return real(p,m);}
FOPEN_FN(fopen)
FOPEN_FN(fopen64)
int openat(int fd,const char*p,int flags,...){static int(*real)(int,const char*,int,...)=NULL;if(!real)real=dlsym(RTLD_NEXT,"openat");char abs[PATH_MAX];const char *q=p;if(p[0]!='/'&&fd!=AT_FDCWD){char link[64],base[PATH_MAX];snprintf(link,sizeof(link),"/proc/self/fd/%d",fd);ssize_t n=readlink(link,base,sizeof(base)-1);if(n<0)return -1;base[n]=0;snprintf(abs,sizeof(abs),"%s/%s",base,p);q=abs;}if((flags&(O_WRONLY|O_RDWR|O_CREAT|O_TRUNC))||!permitted(q)){errno=EACCES;return -1;}return real(fd,p,flags);}
