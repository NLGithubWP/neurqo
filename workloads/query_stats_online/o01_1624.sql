SELECT COUNT(*) FROM badges as b, users as u WHERE b.UserId= u.Id AND b.Date<='2013-03-21 11:21:37'::timestamp AND u.UpVotes>=0;
