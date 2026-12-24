SELECT COUNT(*) FROM badges as b, users as u WHERE b.UserId= u.Id AND b.Date>='2014-07-02 16:05:34'::timestamp AND u.UpVotes>=107;
