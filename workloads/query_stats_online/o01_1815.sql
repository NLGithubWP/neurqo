SELECT COUNT(*) FROM badges as b, users as u WHERE b.UserId= u.Id AND b.Date>='2013-05-10 11:04:04'::timestamp AND u.UpVotes>=0;
