SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2013-09-02 01:07:08'::timestamp AND c.Score=0;
