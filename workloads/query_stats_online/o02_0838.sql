SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2014-07-02 16:05:34'::timestamp AND c.Score=0;
