SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2010-07-22 16:07:55'::timestamp AND c.Score=0;
