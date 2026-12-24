SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2014-06-11 11:47:42'::timestamp AND c.CreationDate>='2013-06-30 04:26:35'::timestamp AND c.Score=0;
